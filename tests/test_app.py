from app import allowed_file


def test_allowed_file_accepts_supported_image_extensions():
    assert allowed_file("portrait.jpg")
    assert allowed_file("portrait.JPEG")
    assert allowed_file("portrait.png")
    assert allowed_file("portrait.webp")


def test_allowed_file_rejects_unsupported_extensions():
    assert not allowed_file("archive.zip")
    assert not allowed_file("no-extension")
