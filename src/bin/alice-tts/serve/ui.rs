use axum::http::header;
use axum::response::Html;

pub(super) async fn index() -> ([(header::HeaderName, &'static str); 1], Html<&'static str>) {
    (
        [(header::CONTENT_SECURITY_POLICY, "default-src 'self'; media-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")],
        Html(include_str!("ui/index.html")),
    )
}

pub(super) async fn style() -> ([(header::HeaderName, &'static str); 1], &'static str) {
    (
        [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
        include_str!("ui/style.css"),
    )
}

pub(super) async fn script() -> ([(header::HeaderName, &'static str); 1], &'static str) {
    (
        [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
        include_str!("ui/app.js"),
    )
}
