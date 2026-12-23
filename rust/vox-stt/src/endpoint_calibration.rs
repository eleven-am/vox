//! The calibrated model that turns a Smart Turn score and the session's pause
//! history into the risk that the speaker resumes.

const PRIOR: [f64; 5] = [
    -2.08311157721980944e+00,
    -1.55954900277685016e+00,
    -5.18560177146782819e-01,
    -3.70944971617292785e-01,
    5.65249486000840240e-01,
];
const LOG_SCALE: f64 = -3.67574193788176906e-01;
const LOG_SHAPE: f64 = 2.29266070092998575e+00;

/// The largest resume risk at which a pause ends the turn.
pub(crate) const MAX_RESUME_RISK: f32 = 3.30540715367533267e-05;

/// The calibrated probability that the speaker resumes after a pause that
/// has lasted `pause_samples`.
///
/// A logistic prior over the Smart Turn score and the session's earlier
/// resumed pauses and voiced audio is combined with a log-logistic survival
/// of the pause's length, so the risk falls as the pause grows.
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
