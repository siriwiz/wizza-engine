"""Local Qwen4 image embeddings for the native GENI protocol."""
import base64
from collections import OrderedDict
from hashlib import sha256
from contextlib import contextmanager
from io import BytesIO
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "cache" / "vision"
ENCODER = ROOT / "bin" / ("strata-vision.exe" if os.name == "nt" else "strata-vision")
if not ENCODER.is_file():
    ENCODER = DIR / ENCODER.name
sys.path.insert(0, str(ROOT / "tools"))
# Prefer the bundled readers. Support existing local installs too.
sys.path.append(str(ROOT / "cache" / "studio-docs"))
PROJECTOR = DIR / "mmproj-Qwen4-35B-A3B-F16.gguf"
PAD = "<|image_pad|>"
_slot = threading.BoundedSemaphore(1)
# Protected by _slot. At most 8 x 1024 x 2048 floats (~64 MiB) in RAM.
_recent = OrderedDict()


PROJECTOR_SIZE = 899283104
_install_lock = threading.Lock()


def unavailable_reason(tok):
    if not ENCODER.is_file() or not os.access(ENCODER, os.X_OK):
        return f"Missing or non-executable {ENCODER.name}. Restore the vision encoder from the matching Wizza package."
    try:
        from PIL import Image, ImageOps
    except (ImportError, OSError):
        return "Pillow is unavailable. Restore the bundled Python packages or rerun the Linux launcher."
    for piece, expected in ((PAD, 248056), ("<|vision_start|>", 248053), ("<|vision_end|>", 248054)):
        if tok.encode(piece) != [expected]:
            return f"Incompatible Qwen4 tokenizer. Expected {piece} at ID {expected}. Check the GGUF and rebuild its tokenizer."
    return ""


def available(tok):
    return not unavailable_reason(tok)


# Avoid hashing 899 MB on each health poll. Recheck after any replacement.
_verified = None
_verify_lock = threading.Lock()


_poll_lock = threading.Lock()
_verifier = None


def _signature():
    try:
        stat = PROJECTOR.stat()
        if stat.st_size == PROJECTOR_SIZE:
            return PROJECTOR, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns
    except OSError:
        pass
    return None


def projector_status():
    """Nonblocking health check. None indicates verification in progress."""
    global _verifier
    key = _signature()
    if key is None:
        return False
    with _poll_lock:
        cached = _verified
        if cached and cached[0] == key:
            return cached[1]
        if _verifier is None or not _verifier.is_alive():
            _verifier = threading.Thread(target=projector_ready, name="wizza-vision-check", daemon=True)
            _verifier.start()
    return None


def projector_ready():
    global _verified
    try:
        with _verify_lock:
            key = _signature()
            if key is None:
                return False
            if not _verified or _verified[0] != key:
                import setup_studio_files as setup
                _verified = key, setup.checksum(PROJECTOR) == setup.digest
            return _verified[1] and key == _signature()
    except OSError:
        return False


def download_bytes():
    try:
        return PROJECTOR.with_suffix(".gguf.part").stat().st_size
    except OSError:
        return 0


def ensure_projector():
    # Serialized even when several Studio tabs attach their first picture together.
    with _install_lock:
        if projector_ready():
            return
        helper = ROOT / "tools" / "setup_studio_files.py"
        print("[wizza] Preparing Qwen4 vision projector (899 MB) for the first image.", flush=True)
        subprocess.run([sys.executable, "-B", str(helper)], cwd=ROOT, check=True, timeout=1000,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if not projector_ready():
            raise OSError("Missing Qwen4 projector")


def _normalize(url, path):
    from PIL import Image, ImageOps
    if not isinstance(url, str) or not re.match(r"^data:image/(?:jpe?g|png|webp|gif);base64,", url, re.I):
        raise ValueError("Use a PNG, JPEG, GIF or WebP data URL. Remote images are disabled.")
    if len(url) > 12 * 1024 * 1024:
        raise ValueError("Image exceeds 9 MiB.")
    try:
        data = base64.b64decode(url.split(",", 1)[1], validate=True)
        with Image.open(BytesIO(data), formats=["PNG", "JPEG", "WEBP", "GIF"]) as im:
            if im.width * im.height > 25000000 or max(im.size) > 16384:
                raise ValueError()
            im.thumbnail((1536, 1536))
            img = ImageOps.exif_transpose(im).convert("RGBA")
            bg = Image.new("RGB", img.size, "white")
            bg.paste(img, mask=img.getchannel("A"))
            bg.save(path, "PNG")
    except Exception as exc:
        raise ValueError("Invalid or oversized image (maximum 25 MP).") from exc


def has_images(messages):
    return any(isinstance(p, dict) and p.get("type") in ("image", "input_image", "image_url")
               for m in messages if isinstance(m, dict) and isinstance(m.get("content"), list)
               for p in m["content"])


@contextmanager
def prepare(messages, cwd):
    # Only generated relative paths ever enter the native line protocols.
    if not projector_ready():
        # Keep remote API calls from triggering a large download without opt-in.
        if os.getenv("WIZZA_VISION_DOWNLOAD") != "1":
            raise ValueError("Qwen4 projector missing or damaged. Attach a picture in Studio to repair it or set WIZZA_VISION_DOWNLOAD=1.")
        try:
            ensure_projector()
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("Could not install the verified Qwen4 projector. Check curl, connectivity and disk space.") from exc
    with tempfile.TemporaryDirectory(dir=DIR, prefix="img-") as tmp:
        folder = Path(tmp)
        tasks, items, result = [], [], []
        records = {}
        with _slot:
            model_revision = (PROJECTOR.stat().st_mtime_ns, ENCODER.stat().st_mtime_ns)
            for msg in messages:
                content = msg.get("content")
                if not isinstance(content, list):
                    result.append(msg)
                    continue
                parts = []
                for p in content:
                    kind = p.get("type") if isinstance(p, dict) else ""
                    if kind in ("text", "input_text"):
                        parts.append(str(p.get("text", "")))
                    elif kind in ("image", "image_url", "input_image") and msg.get("role") == "user":
                        i = len(items)
                        if i >= 8:
                            raise ValueError("Maximum 8 images per conversation. Start a new chat.")
                        url = p.get("image_url", p.get("image"))
                        if isinstance(url, dict):
                            url = url.get("url")
                        if not isinstance(url, str) or len(url) > 12 * 1024 * 1024:
                            raise ValueError("Invalid or oversized inline image.")
                        key = (model_revision, sha256(url.encode()).digest())
                        if key not in records:
                            if key in _recent:
                                records[key] = _recent[key]
                            else:
                                _normalize(url, folder / f"{i}.png")
                                tasks.append(f"ENC {i}.png {i}.sve\n")
                                records[key] = folder / f"{i}.sve"
                        items.append((parts, len(parts), key))
                        parts.append("")
                    else:
                        raise ValueError("Use user images and text parts only.")
                result.append(dict(msg, content=parts))
            if tasks:
                proc = subprocess.run([str(ENCODER), "--mmproj", str(PROJECTOR), "--threads", "10",
                                       "--max-tokens", "1024"], cwd=folder, timeout=150,
                                      input=("".join(tasks) + "QUIT\n").encode(), capture_output=True,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if proc.returncode or proc.stdout.count(b"OK ") != len(tasks):
                    raise ValueError("Qwen4 image encoder failed. Try a smaller PNG or JPEG.")
            out = folder / "input.sve"
            with out.open("wb") as dest:
                for parts, pos, key in items:
                    blob = records[key]
                    if isinstance(blob, Path):
                        blob = records[key] = blob.read_bytes()
                    if len(blob) < 20:
                        raise ValueError("Incomplete vision output.")
                    magic, n, x, y, width = struct.unpack("<5i", blob[:20])
                    if (magic != 0x31455653 or width != 2048 or n != x*y or not 0 < n <= 1024
                            or len(blob) != 20 + 4*n*width):
                        raise ValueError("Incompatible vision output.")
                    parts[pos] = "<|vision_start|>" + PAD*n + "<|vision_end|>"
                    dest.write(blob)
                    _recent[key] = blob
                    _recent.move_to_end(key)
                    if len(_recent) > 8:
                        _recent.popitem(last=False)
            for msg in result:
                if isinstance(msg.get("content"), list):
                    msg["content"] = "\n".join(msg["content"])
        name = os.path.relpath(out, cwd).replace("\\", "/")
        if any(c.isspace() for c in name):
            raise ValueError("Vision cache path must be relative to the engine working directory.")
        yield result, name
