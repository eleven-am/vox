const PRIOR: [f64; 5] = [
    -2.09132924894490335e+00,
    -1.55945782602333605e+00,
    -5.18762398256073953e-01,
    -3.67270386629269197e-01,
    5.67373970422718643e-01,
];
const LOG_SCALE: f64 = -3.67574197508741263e-01;
const LOG_SHAPE: f64 = 2.29266070503498831e+00;

pub(crate) const MAX_RESUME_RISK: f32 = 3.28840615111403167e-05;

pub(crate) fn risk(
    smart_turn_score: f32,
    pause_samples: u64,
    prior_resumes: u32,
    prior_pause_samples: u64,
    voiced_samples: u64,
) -> f32 {
    let rate = f64::from(crate::SAMPLE_RATE);
    let features = [
        1.0,
        2.0 * f64::from(smart_turn_score) - 1.0,
        f64::from(prior_resumes).ln_1p(),
        (prior_pause_samples as f64 / rate).ln_1p(),
        (voiced_samples as f64 / rate).ln_1p(),
    ];
    let prior: f64 = PRIOR
        .iter()
        .zip(features)
        .map(|(weight, value)| weight * value)
        .sum();
    let log_survival = if pause_samples == 0 {
        0.0
    } else {
        let log_odds = LOG_SHAPE.exp() * ((pause_samples as f64 / rate).ln() - LOG_SCALE);
        -(log_odds.max(0.0) + (-log_odds.abs()).exp().ln_1p())
    };
    let log_odds = prior + log_survival;
    let exp = (-log_odds.abs()).exp();
    if log_odds >= 0.0 {
        (1.0 / (1.0 + exp)) as f32
    } else {
        (exp / (1.0 + exp)) as f32
    }
}
