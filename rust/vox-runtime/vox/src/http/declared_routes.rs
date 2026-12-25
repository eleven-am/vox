//! Test helper: the method and path of every handler a router registers.

use std::{collections::BTreeSet, sync::LazyLock};

use axum::Router;
use regex::Regex;

const ALL_METHODS: [&str; 9] = [
    "GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE", "CONNECT",
];

static ROUTE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"RouteId\((\d+)\): MethodRouter\(MethodRouter \{ (.*?) allow_header").unwrap()
});
static HANDLER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(get|head|delete|options|patch|post|put|trace|connect): (?:BoxedHandler|Route)")
        .unwrap()
});
static ANY_METHOD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"fallback: BoxedHandler").unwrap());
static PATH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"RouteId\((\d+)\): "(/[^"]*)""#).unwrap());

/// The method and path of every handler registered on `router`, read from
/// its `Debug` output, which axum 0.8.9 (pinned) prints in full. A route
/// registered for any method (`any`, or a method router's fallback) lists
/// every method.
pub(crate) fn declared_routes<S>(router: &Router<S>) -> BTreeSet<(String, String)> {
    let debug = format!("{router:?}");
    let section = debug
        .split_once("fallback_router")
        .map_or(debug.as_str(), |(routes, _)| routes);
    let (routes, paths) = section
        .split_once("node: Node")
        .expect("the router prints its path node");
    let mut declared = BTreeSet::new();
    for route in ROUTE.captures_iter(routes) {
        let path = PATH
            .captures_iter(paths)
            .find(|path| path[1] == route[1])
            .expect("every route has a path");
        for handler in HANDLER.captures_iter(&route[2]) {
            declared.insert((handler[1].to_uppercase(), path[2].to_owned()));
        }
        if ANY_METHOD.is_match(&route[2]) {
            for method in ALL_METHODS {
                declared.insert((method.to_owned(), path[2].to_owned()));
            }
        }
    }
    assert!(!declared.is_empty(), "no routes were read from {debug}");
    declared
}

#[cfg(test)]
mod tests {
    use axum::routing::{any, get};

    use super::*;

    #[test]
    fn every_method_a_route_answers_is_listed() {
        let router: Router = Router::new()
            .route("/a", get(|| async {}).delete(|| async {}))
            .route("/b", any(|| async {}));
        let declared = declared_routes(&router);
        assert!(declared.contains(&("GET".into(), "/a".into())));
        assert!(declared.contains(&("DELETE".into(), "/a".into())));
        for method in ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE"] {
            assert!(declared.contains(&(method.into(), "/b".into())), "{method}");
        }
    }
}
