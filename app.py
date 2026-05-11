"""Flask application for the image deepfake detection demo."""

from __future__ import annotations

from importlib import import_module, util

from deepfake_detector import ImageDeepfakeDetector

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}


def allowed_file(filename: str) -> bool:
    """Return True when the filename has a supported image extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def create_app():
    """Create and configure the Flask application."""
    if util.find_spec("flask") is None:
        raise RuntimeError("Flask is required to run the web app. Install the project dependencies first.")

    flask = import_module("flask")
    web_app = flask.Flask(__name__)
    web_app.config["SECRET_KEY"] = "change-me-in-production"
    detector = ImageDeepfakeDetector()

    @web_app.get("/")
    def index():
        """Render the upload form."""
        return flask.render_template("index.html")

    @web_app.post("/analyze")
    def analyze():
        """Analyze an uploaded image and show the result."""
        uploaded_file = flask.request.files.get("image")
        if uploaded_file is None or uploaded_file.filename == "":
            flask.flash("Please choose an image to analyze.")
            return flask.redirect(flask.url_for("index"))
        if not allowed_file(uploaded_file.filename):
            flask.flash("Upload a JPG, PNG, or WEBP image.")
            return flask.redirect(flask.url_for("index"))

        result = detector.analyze_file(uploaded_file.stream)
        return flask.render_template("index.html", result=result)

    return web_app


app = create_app() if util.find_spec("flask") is not None else None

if __name__ == "__main__":
    create_app().run(debug=True)
