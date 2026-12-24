use super::{catalogue, ontology::Ancestors, windowing::frame_ranges, SoundModel};
use crate::speech_context::{
    cancellation::Cancellation,
    model_error::ModelError,
    model_fixtures::{model_dir, models_dir, read_clip},
    observations::{SoundClass, SoundObservations},
    sample_time::sample_ms,
};

const ONTOLOGY: &str = r#"[
    {"id": "/m/root", "name": "Root", "child_ids": ["/m/animal", "/m/human"]},
    {"id": "/m/animal", "name": "Animal", "child_ids": ["/m/dog"]},
    {"id": "/m/human", "name": "Human", "child_ids": ["/m/laughter", "/m/dog"]},
    {"id": "/m/dog", "name": "Dog", "child_ids": ["/m/bark"]},
    {"id": "/m/bark", "name": "Bark", "child_ids": []},
    {"id": "/m/laughter", "name": "Laughter", "child_ids": []}
]"#;

const LABELS: &str =
    "index,mid,display_name\n0,/m/bark,\"Bark\"\n1,/m/laughter,\"Laughter, human\"\n";

fn ancestors_of(id: &str) -> Vec<String> {
    Ancestors::parse(ONTOLOGY).unwrap().of(id).unwrap().to_vec()
}

fn frame_spans(length: usize) -> Vec<(u64, u64)> {
    frame_ranges(length)
        .into_iter()
        .map(|range| (sample_ms(range.start), sample_ms(range.end)))
        .collect()
}

fn loudest_classes(observations: &SoundObservations, count: usize) -> Vec<&SoundClass> {
    let peak = |class: usize| {
        observations
            .frames
            .iter()
            .map(|frame| frame.scores[class])
            .fold(0.0, f32::max)
    };
    let mut ranked: Vec<usize> = (0..observations.classes.len()).collect();
    ranked.sort_by(|a, b| peak(*b).total_cmp(&peak(*a)));
    ranked
        .into_iter()
        .take(count)
        .map(|class| &observations.classes[class])
        .collect()
}

fn id_of<'a>(observations: &'a SoundObservations, label: &str) -> &'a str {
    &observations
        .classes
        .iter()
        .find(|class| class.label == label)
        .unwrap()
        .id
}

#[test]
fn ancestors_list_each_parents_ancestors_before_the_parent() {
    assert_eq!(
        ancestors_of("/m/bark"),
        ["/m/root", "/m/animal", "/m/human", "/m/dog"]
    );
}

#[test]
fn a_root_class_has_no_ancestors() {
    assert!(ancestors_of("/m/root").is_empty());
}

#[test]
fn an_unknown_class_has_no_ancestors() {
    assert!(Ancestors::parse(ONTOLOGY)
        .unwrap()
        .of("/m/absent")
        .is_none());
}

#[test]
fn an_ontology_cycle_is_rejected() {
    let cyclic = r#"[{"id":"a","child_ids":["b"]},{"id":"b","child_ids":["a"]}]"#;
    assert!(
        matches!(Ancestors::parse(cyclic), Err(ModelError::Invalid(reason)) if reason.contains("cycle"))
    );
}

#[test]
fn an_unknown_child_is_rejected() {
    let dangling = r#"[{"id":"a","child_ids":["b"]}]"#;
    assert!(
        matches!(Ancestors::parse(dangling), Err(ModelError::Invalid(reason)) if reason.contains("missing"))
    );
}

#[test]
fn a_duplicate_ontology_id_is_rejected() {
    let duplicated = r#"[{"id":"a","child_ids":[]},{"id":"a","child_ids":[]}]"#;
    assert!(
        matches!(Ancestors::parse(duplicated), Err(ModelError::Invalid(reason)) if reason.contains("duplicate"))
    );
}

#[test]
fn the_catalogue_joins_labels_with_ancestors_in_index_order() {
    let classes = catalogue::build(LABELS, ONTOLOGY).unwrap();

    assert_eq!(classes.len(), 2);
    assert_eq!(
        (classes[0].id.as_str(), classes[0].label.as_str()),
        ("/m/bark", "Bark")
    );
    assert_eq!(
        classes[0].ancestor_ids,
        ["/m/root", "/m/animal", "/m/human", "/m/dog"]
    );
    assert_eq!(classes[1].label, "Laughter, human");
    assert_eq!(classes[1].ancestor_ids, ["/m/root", "/m/human"]);
}

#[test]
fn a_label_missing_from_the_ontology_is_rejected() {
    let labels = "index,mid,display_name\n0,/m/absent,\"Absent\"\n";
    assert!(matches!(
        catalogue::build(labels, ONTOLOGY),
        Err(ModelError::Invalid(_))
    ));
}

#[test]
fn label_indices_must_be_consecutive_from_zero() {
    let labels = "index,mid,display_name\n1,/m/bark,\"Bark\"\n";
    assert!(matches!(
        catalogue::build(labels, ONTOLOGY),
        Err(ModelError::Invalid(_))
    ));
}

#[test]
fn frames_follow_the_yamnet_timing_for_a_7_3_second_input() {
    let spans = frame_spans(116_800);

    assert_eq!(spans.len(), 14);
    assert_eq!(spans[0], (0, 960));
    assert_eq!(spans[1], (480, 1440));
    assert_eq!(spans[13], (6240, 7200));
}

#[test]
fn audio_shorter_than_a_frame_gives_one_frame_and_no_audio_gives_none() {
    assert_eq!(frame_spans(1000), [(0, 960)]);
    assert!(frame_ranges(0).is_empty());
}

#[test]
fn loading_from_a_directory_without_the_model_names_the_missing_file() {
    let empty = tempfile::tempdir().unwrap();
    assert!(matches!(
        SoundModel::load(empty.path(), 1),
        Err(ModelError::MissingFile(path)) if path.ends_with("model.int8.onnx")
    ));
}

#[test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
fn every_frame_scores_every_class_in_catalogue_order() {
    let models = models_dir();
    let model = SoundModel::load(&model_dir(&models, "sounds"), 3).unwrap();
    let observations = model
        .observe(&read_clip(&models, "ced/7.wav"), &Cancellation::default())
        .unwrap();

    assert_eq!(observations.classes.len(), 527);
    assert_eq!(observations.frames.len(), 4);
    for frame in &observations.frames {
        assert_eq!(frame.scores.len(), 527);
        assert!(frame.scores.iter().all(|score| (0.0..=1.0).contains(score)));
    }
}

#[test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
fn a_dog_bark_clip_scores_bark_in_the_top_three_under_dog() {
    let models = models_dir();
    let model = SoundModel::load(&model_dir(&models, "sounds"), 3).unwrap();
    let observations = model
        .observe(&read_clip(&models, "ced/12.wav"), &Cancellation::default())
        .unwrap();
    let top = loudest_classes(&observations, 3);

    let bark = top
        .iter()
        .find(|class| class.label == "Bark")
        .expect("Bark is in the top three");
    assert!(bark
        .ancestor_ids
        .iter()
        .any(|id| id == id_of(&observations, "Dog")));
}

#[test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
fn a_laughter_clip_scores_a_laughter_class_in_the_top_three() {
    let models = models_dir();
    let model = SoundModel::load(&model_dir(&models, "sounds"), 3).unwrap();
    let observations = model
        .observe(&read_clip(&models, "ced/4.wav"), &Cancellation::default())
        .unwrap();
    let laughter = id_of(&observations, "Laughter");

    assert!(loudest_classes(&observations, 3)
        .iter()
        .any(|class| class.id == laughter || class.ancestor_ids.iter().any(|id| id == laughter)));
}

#[test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
fn a_siren_clip_scores_siren_first() {
    let models = models_dir();
    let model = SoundModel::load(&model_dir(&models, "sounds"), 3).unwrap();
    let observations = model
        .observe(&read_clip(&models, "ced/8.wav"), &Cancellation::default())
        .unwrap();

    assert_eq!(loudest_classes(&observations, 1)[0].label, "Siren");
}

#[test]
#[ignore = "requires VOX_CONTEXT_MODELS"]
fn a_cancelled_analysis_stops_before_scoring() {
    let models = models_dir();
    let model = SoundModel::load(&model_dir(&models, "sounds"), 3).unwrap();
    let cancellation = Cancellation::default();
    cancellation.cancel();
    assert!(matches!(
        model.observe(&read_clip(&models, "ced/7.wav"), &cancellation),
        Err(ModelError::Cancelled)
    ));
}
