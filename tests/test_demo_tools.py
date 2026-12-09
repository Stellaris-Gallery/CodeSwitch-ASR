"""CPU-only tests for the presentation demo tooling (PR #28).

scripts/export_demo_data.py, scripts/build_demo_html.py and codeswitch_asr.demo_audio.
No model is loaded: inference is not tested here, only the logic around it.
"""

import csv
import importlib.util
import json
import os
import re
from pathlib import Path

import pytest

from codeswitch_asr.demo_audio import (
    REPO_ROOT,
    DemoAudioError,
    approved_demo_dir,
    is_inside,
    looks_within,
    portable_path,
    read_verified,
    resolve_demo_audio,
    sha256_file,
)
from codeswitch_asr.evaluate import compute_mer, greedy_ctc_decode
from codeswitch_asr.normalize import tokenize

REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


export = _load("export_demo_data")
builder = _load("build_demo_html")


# ---- fixtures ----------------------------------------------------------------------------

@pytest.fixture
def tree(tmp_path):
    """tmp/recordings/{demo,ours}/ with one fake WAV each (contents are just bytes)."""
    demo = tmp_path / "recordings" / "demo"
    ours = tmp_path / "recordings" / "ours"
    demo.mkdir(parents=True)
    ours.mkdir(parents=True)
    (demo / "zoom.wav").write_bytes(b"RIFF-demo-audio")
    (ours / "participant.wav").write_bytes(b"RIFF-private-audio")
    return {"root": tmp_path, "demo": demo, "ours": ours, "private": (ours,)}


def _symlink(link: Path, target: Path):
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available on this system")


# ---- 1. path protection ------------------------------------------------------------------

def test_demo_audio_inside_approved_folder_is_accepted(tree):
    real = resolve_demo_audio(tree["demo"] / "zoom.wav", tree["demo"], tree["private"])
    assert real == (tree["demo"] / "zoom.wav").resolve()


@pytest.mark.parametrize("make_path", [
    lambda t: t["ours"] / "participant.wav",                                  # absolute
    lambda t: t["demo"] / ".." / "ours" / "participant.wav",                  # traversal
    lambda t: Path(os.path.relpath(t["ours"] / "participant.wav")),           # relative
])
def test_private_audio_is_refused_however_it_is_written(tree, make_path):
    with pytest.raises(DemoAudioError, match="private"):
        resolve_demo_audio(make_path(tree), tree["demo"], tree["private"])


def test_symlink_into_private_folder_is_refused(tree):
    link = tree["demo"] / "innocent.wav"
    _symlink(link, tree["ours"] / "participant.wav")
    with pytest.raises(DemoAudioError, match="private"):
        resolve_demo_audio(link, tree["demo"], tree["private"])


def test_symlinked_demo_folder_pointing_into_private_folder_is_refused(tree):
    link = tree["root"] / "demo_link"
    _symlink(link, tree["ours"])
    with pytest.raises(DemoAudioError):
        approved_demo_dir(link, tree["private"])


def test_folder_containing_private_audio_cannot_be_the_demo_folder(tree):
    with pytest.raises(DemoAudioError, match="private|overlaps"):
        approved_demo_dir(tree["root"] / "recordings", tree["private"])


def test_audio_outside_the_demo_folder_is_refused(tree):
    other = tree["root"] / "elsewhere.wav"
    other.write_bytes(b"x")
    with pytest.raises(DemoAudioError, match="outside the approved demo folder"):
        resolve_demo_audio(other, tree["demo"], tree["private"])


def test_private_name_matching_is_conservative_about_case():
    # used only for PRIVATE folders, where over-refusing is the safe failure
    assert looks_within(Path("/x/Recordings/Ours/a.wav"), Path("/x/recordings/ours"))
    assert not looks_within(Path("/x/recordings/ourselves/a.wav"), Path("/x/recordings/ours"))


def test_approved_folder_containment_follows_the_filesystem(tmp_path):
    """demo/ and DEMO/ are different folders on a case-sensitive filesystem (Linux,
    case-sensitive APFS) and the same folder on a case-insensitive one. Either way the
    answer must come from the disk, not from string comparison."""
    demo = tmp_path / "demo"
    demo.mkdir()
    upper = tmp_path / "DEMO"
    try:
        upper.mkdir()
    except FileExistsError:
        pytest.skip("case-insensitive filesystem: demo/ and DEMO/ are the same folder here")
    sibling_audio = upper / "unapproved.wav"
    sibling_audio.write_bytes(b"x")
    assert not is_inside(sibling_audio.resolve(), demo.resolve())
    with pytest.raises(DemoAudioError, match="outside the approved demo folder"):
        resolve_demo_audio(sibling_audio, demo, private_dirs=())
    # and the approved folder itself still works
    (demo / "ok.wav").write_bytes(b"y")
    assert resolve_demo_audio(demo / "ok.wav", demo, private_dirs=()) == (demo / "ok.wav").resolve()


def test_approved_folder_given_with_other_case_on_case_insensitive_fs(tmp_path):
    demo = tmp_path / "demo"
    demo.mkdir()
    (demo / "ok.wav").write_bytes(b"y")
    if not (tmp_path / "DEMO").exists():
        pytest.skip("case-sensitive filesystem: DEMO/ is a different (missing) folder here")
    # same folder on disk -> accepted even though the spelling differs
    assert resolve_demo_audio(demo / "ok.wav", tmp_path / "DEMO", private_dirs=())


def test_case_variant_of_private_folder_name_is_refused(tmp_path):
    demo = tmp_path / "demo"
    demo.mkdir()
    shouty = tmp_path / "Recordings" / "OURS"
    shouty.mkdir(parents=True)
    (shouty / "p.wav").write_bytes(b"x")
    with pytest.raises(DemoAudioError, match="private"):
        resolve_demo_audio(shouty / "p.wav", demo, private_dirs=())


def test_read_clips_refuses_private_audio(tree):
    clips_csv = tree["demo"] / "clips.csv"
    with clips_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "audio_path", "text"])
        w.writerow(["bad", "../ours/participant.wav", "我们用 Zoom 开会"])
    # refused by the recordings/ours folder-name rule, which applies in any checkout
    with pytest.raises(SystemExit, match="private"):
        export.read_clips(clips_csv, tree["demo"])


def test_read_clips_records_relative_path(tree):
    clips_csv = tree["demo"] / "clips.csv"
    clips_csv.write_text("id,audio_path,text\nzoom,zoom.wav,我们用 Zoom 开会\n", encoding="utf-8")
    clips = export.read_clips(clips_csv, tree["demo"])
    assert clips[0]["audio_relpath"] == "zoom.wav"


# ---- 2. audio identity -------------------------------------------------------------------

def _page_data(tree, digest):
    clip = {"id": "zoom", "audio_relpath": "zoom.wav", "duration": 1.0, "peaks": [0.5],
            "reference": {"text": "我们用 Zoom 开会", "tokens": []}, "models": []}
    if digest is not None:
        clip["audio_sha256"] = digest
    return {"provenance": {}, "clips": [clip]}


def test_build_embeds_audio_when_digest_matches(tree):
    digest = sha256_file(tree["demo"] / "zoom.wav")
    page = builder.build(_page_data(tree, digest), tree["demo"])
    assert "data:audio/wav;base64," in page
    assert str(tree["root"]) not in page          # no local folder names in the page


def test_build_fails_closed_when_audio_was_replaced(tree):
    digest = sha256_file(tree["demo"] / "zoom.wav")
    (tree["demo"] / "zoom.wav").write_bytes(b"RIFF-a-different-recording")
    with pytest.raises(DemoAudioError, match="changed since export"):
        builder.build(_page_data(tree, digest), tree["demo"])


def test_build_fails_closed_without_digest(tree):
    with pytest.raises(DemoAudioError, match="no recorded SHA-256"):
        builder.build(_page_data(tree, None), tree["demo"])


def test_build_refuses_private_audio_via_relpath(tree):
    data = _page_data(tree, "0" * 64)
    data["clips"][0]["audio_relpath"] = "../ours/participant.wav"
    with pytest.raises(DemoAudioError, match="private"):
        builder.build(data, tree["demo"])


def test_read_verified_returns_exact_bytes(tree):
    path = tree["demo"] / "zoom.wav"
    assert read_verified(path, sha256_file(path)) == path.read_bytes()


# ---- 3. CTC emission collapse --------------------------------------------------------------

SYMBOLS = ["<blank>", "[UNK]", "|", "我", "们", "Z", "O", "M"]


def test_ctc_emissions_merge_repeats_and_drop_blanks():
    # blank 我 我 blank 我 | Z O blank O M  ->  repeats merge only within a run
    argmax = [0, 3, 3, 0, 3, 2, 5, 6, 0, 6, 7]
    em = export.ctc_emissions(argmax, blank_id=0)
    assert [SYMBOLS[e["id"]] for e in em] == ["我", "我", "|", "Z", "O", "O", "M"]
    assert (em[0]["start"], em[0]["end"]) == (1, 3)       # one run of two frames


def test_emission_units_match_the_evaluation_decoder():
    import torch

    class Tok:
        pad_token_id = 0
        word_delimiter_token = "|"

        def convert_tokens_to_ids(self, token):
            return SYMBOLS.index(token)

        def convert_ids_to_tokens(self, idx):
            return SYMBOLS[idx]

    argmax = [0, 3, 3, 0, 4, 2, 5, 6, 0, 6, 7, 0]
    decoded = greedy_ctc_decode(torch.tensor([argmax]), Tok())[0]
    units = export.emissions_to_units(export.ctc_emissions(argmax, 0), SYMBOLS, 0.02)
    times, matched = export.time_tokens(decoded, units, len(argmax) * 0.02)
    assert matched
    assert [u["text"] for u in units] == ["我", "们", "ZOOM"]
    assert tokenize(decoded) == ["我", "们", "ZOOM"]
    assert times == [0.02, 0.08, 0.12]


def test_time_tokens_fall_back_to_even_spacing_when_units_disagree():
    times, matched = export.time_tokens("我们", [{"text": "开会", "start": 0, "end": 1}], 2.0)
    assert not matched and times == [0.5, 1.5]


# ---- 4. MER agrees with the project's compute_mer -----------------------------------------

@pytest.mark.parametrize("ref,hyp", [
    ("我们用 Zoom 开会", "我们用 zoom 开会了"),
    ("我们明天 meeting 前把 slides 改完", "我们明天 meeting 把 slide 改完"),
    ("I B M 的 offer", "IBM 的 offer offer"),
    ("这个 project 很 cool", ""),
    ("hello world", "goodbye cruel world"),
])
def test_alignment_mer_equals_compute_mer(ref, hyp):
    al = export.align_tokens(tokenize(ref), tokenize(hyp))
    expected = compute_mer([ref], [hyp])
    assert al["mer"] == pytest.approx(round(expected["mer"], 4))
    assert (al["S"], al["D"], al["I"]) == (
        expected["substitutions"], expected["deletions"], expected["insertions"])
    # the reading-order pairs cover every reference and hypothesis token exactly once
    assert sorted(r for r, _, _ in al["pairs"] if r >= 0) == list(range(len(tokenize(ref))))
    assert sorted(h for _, h, _ in al["pairs"] if h >= 0) == list(range(len(tokenize(hyp))))


# ---- 5. HTML generation and labels ----------------------------------------------------------

def test_portable_path_never_exposes_absolute_folders(tmp_path):
    inside = REPO_ROOT / "checkpoints" / "ft_cs_dialogue_noise_ours" / "best"
    assert portable_path(inside) == "checkpoints/ft_cs_dialogue_noise_ours/best"
    outside = tmp_path / "some" / "where" / "ft_cs_dialogue_noise_ours" / "best"
    outside.mkdir(parents=True)
    ident = portable_path(outside)
    assert ident == "external:ft_cs_dialogue_noise_ours/best"
    assert str(tmp_path) not in ident


def _realistic_provenance(checkpoint: Path) -> dict:
    """The provenance block exactly as export_demo_data.main() builds it (checkpoint part)."""
    return {"created": "2026-12-09T12:00:00-08:00", "git_commit": "386d4e9",
            "script": "scripts/export_demo_data.py",
            "ctc_checkpoint": portable_path(checkpoint), "ctc_label": "B (fine-tuned)",
            "ctc_best_epoch": 5, "ctc_full_dev_mer": 0.2240, "wandb_run": "yct4kikf",
            "whisper": "openai/whisper-large-v2", "device": "cuda"}


def test_generated_html_contains_no_local_checkpoint_path(tree):
    ckpt = tree["root"] / "workstation" / "checkpoints" / "ft_cs_dialogue_noise_ours" / "best"
    ckpt.mkdir(parents=True)
    data = _page_data(tree, sha256_file(tree["demo"] / "zoom.wav"))
    data["provenance"] = _realistic_provenance(ckpt)
    page = builder.build(data, tree["demo"])
    assert str(tree["root"]) not in page and str(ckpt) not in page
    for kept in ("yct4kikf", "386d4e9", "external:ft_cs_dialogue_noise_ours/best"):
        assert kept in page                     # provenance itself is preserved


def test_build_refuses_data_with_a_local_path(tree):
    data = _page_data(tree, sha256_file(tree["demo"] / "zoom.wav"))
    data["provenance"] = {"ctc_checkpoint": str(REPO_ROOT / "checkpoints" / "best")}
    with pytest.raises(DemoAudioError, match="local path"):
        builder.build(data, tree["demo"])


def test_export_provenance_uses_portable_checkpoint_path():
    source = (REPO / "scripts" / "export_demo_data.py").read_text(encoding="utf-8")
    assert '"ctc_checkpoint": portable_path(ckpt)' in source
    assert '"ctc_checkpoint": str(ckpt)' not in source


def test_html_payload_round_trips_and_cannot_close_the_script_tag(tree):
    data = _page_data(tree, sha256_file(tree["demo"] / "zoom.wav"))
    data["clips"][0]["reference"]["text"] = "</script><script>alert(1)</script>"
    page = builder.build(data, tree["demo"], title="Demo <b>")
    match = re.search(r'<script id="demo-data" type="application/json">(.*?)</script>', page, re.S)
    assert match, "data block missing"
    assert "<" not in match.group(1)
    parsed = json.loads(match.group(1))
    assert parsed["clips"][0]["reference"]["text"] == "</script><script>alert(1)</script>"
    assert parsed["clips"][0]["audio_relpath"] == "zoom.wav"
    assert "<title>Demo &lt;b&gt;</title>" in page


@pytest.mark.parametrize("name,label", [
    ("openai/whisper-large-v2", "Whisper large-v2 (zero-shot)"),
    ("openai/whisper-small", "Whisper small (zero-shot)"),
    ("some/other-model", "other-model (zero-shot)"),
])
def test_whisper_label_follows_the_selected_model(name, label):
    assert export.whisper_label(name) == label
