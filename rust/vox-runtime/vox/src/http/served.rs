//! The whole HTTP application `vox serve` listens on: the audio API and the
//! RTC routes behind one access check and one request policy.

use std::{io, sync::Arc};

use axum::Router;

use super::{router, with_request_policy};
use crate::{access::Access, rtc::Rtc, Vox};

/// The HTTP application serving `vox` and `rtc`: every route admitted
/// through `access`, uploads limited to `upload_bytes`, and browser origins
/// limited to the comma-separated `cors_origins`.
///
/// Fails when the upload limit or the origins are invalid, or when voice
/// storage is on without ISIS.
pub async fn served_app(
    vox: Arc<Vox>,
    rtc: &Arc<Rtc>,
    access: Access,
    upload_bytes: usize,
    cors_origins: &str,
) -> io::Result<Router> {
    with_request_policy(
        router(vox, access.clone(), upload_bytes)?.merge(rtc.router(access).await?),
        cors_origins,
    )
}
