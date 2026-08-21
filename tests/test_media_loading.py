from PIL import Image

from hmm.data.actor_dataset import load_rgb_image


def test_jpg_png_webp_mixed_loading(tmp_path):
    paths = []
    for suffix in ("jpg", "png", "webp"):
        path = tmp_path / f"image.{suffix}"
        Image.new("RGB", (8, 8), (10, 20, 30)).save(path)
        paths.append(path)
    images = [load_rgb_image(path) for path in paths]
    assert all(image is not None for image in images)
    assert [image.mode for image in images if image is not None] == ["RGB", "RGB", "RGB"]


def test_corrupt_image_is_skipped(tmp_path):
    corrupt = tmp_path / "bad.jpg"
    corrupt.write_bytes(b"not-an-image")
    assert load_rgb_image(corrupt) is None