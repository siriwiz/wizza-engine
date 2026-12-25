"""Local DFlash-2 discovery. A model name alone is not a compatibility test."""
from pathlib import Path
import re

from wizza_autotune import inspect_gguf_spec


def _identity(name):
    # Quantization, local sharding and packaging don't change the base model.
    s = re.sub(r"(?i)-\d{5}-of-\d{5}$", "", name)
    s = re.sub(r"(?i)^dflash(?:-?2)?[ ._-]+", "", s)
    # GGUF metadata can end in either order, with a quantizer prefix.
    for _ in range(2):
        s = re.sub(r"(?i)[ ._-]+(?:(?:ad|ud|int4)[ ._-]+)?(?:(?:i|p?t)?q[1-8](?:_[a-z0-9]+)*|(?:mx|nv)?fp(?:4|8|16|32)|f8_e4m3|bf16|f16|f32|uncensored|abliterated)$", "", s)
    return re.sub(r"[^a-z0-9]+", "", s.casefold())


def compatible(target, draft):
    if (target.arch != "muse-glimmer" or target.is_moe or target.is_ple_only or target.is_dflash_draft
            or draft.arch not in ("dflash", "dflash2") or draft.is_moe or not draft.is_dflash_draft):
        return False
    taps = draft.draft_layers
    if (not 2 <= draft.draft_block_size <= 256 or draft.is_ple_only or not taps or len(set(taps)) != len(taps)
            or min(taps) < 0 or max(taps) >= target.block_count
            or draft.embedding_length != target.embedding_length or target.embedding_length <= 0
            or draft.selector_rank <= 0 or not 0 < draft.selector_top_k <= target.vocab_size):
        return False
    expected = (draft.selector_rank, target.vocab_size)
    if (target.vocab_size <= 0 or draft.selector_prev != expected or draft.selector_next != expected
            or draft.draft_fc != (len(taps)*target.embedding_length, draft.embedding_length)):
        return False
    return bool(_identity(target.name)) and _identity(target.name) == _identity(draft.base_name or draft.name)


def draft_groups(primary: Path, root: Path | None = None):
    """Use metadata, proximity and available space. Do not infer compatibility from filenames."""
    target = inspect_gguf_spec(primary)
    if target.is_moe or target.is_dflash_draft or target.arch != "muse-glimmer":
        return None
    nearby = primary.parent
    candidates = set()
    for parent in (nearby, nearby / "dflash2", nearby / "draft"):
        if parent.is_dir():
            candidates.update(p.resolve() for p in parent.glob("*.gguf"))
    library = root / "models" if root else None
    other = set()
    if library and library.is_dir():
        other = {p.resolve() for p in library.rglob("*.gguf")
                 if ".cache" not in p.parts} - candidates
    for group in (candidates, other):
        matches = []
        for p in sorted(group):
            if p == primary.resolve() or not p.is_file() or re.search(r"-(?!00001)\d{5}-of-\d{5}\.gguf$", p.name, re.I):
                continue
            try:
                draft = inspect_gguf_spec(p)
                if compatible(target, draft):
                    matches.append((draft.total_gib, p))
            except (ValueError, OSError, OverflowError, TypeError):
                continue
        if matches:
            yield matches


def find_dflash2(primary: Path, root: Path | None = None, *, available_gib=None, context=0):
    target = inspect_gguf_spec(primary)
    for matches in draft_groups(primary, root):
        if context:
            matches = [(size, path) for size, path in matches
                       if (inspect_gguf_spec(path).context_length or context) >= context]
        if matches:
            if len(matches) == 1:
                return matches[0][1]
            if available_gib is None:
                return None
            # Prefer a resident draft, then the largest within budget. If the
            # target spills, reserve as much memory as possible for its layers.
            budget = available_gib - target.total_gib
            fits = [(size, path) for size, path in matches if size <= budget]
            return min(fits or matches, key=lambda x: (-x[0] if fits else x[0], str(x[1])))[1]
    return None
