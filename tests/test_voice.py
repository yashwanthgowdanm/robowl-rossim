"""Round trip: synthesised speech -> recogniser -> parsed order. Needs espeak-ng and ffmpeg."""
import shutil
import subprocess
import pytest
from robowl.commands import parse

pytest.importorskip("pocketsphinx")
if not (shutil.which("espeak-ng") and shutil.which("ffmpeg")):
    pytest.skip("espeak-ng/ffmpeg not installed", allow_module_level=True)

CASES = [
    ("bowl an out swinger at one hundred and five on off stump", "outswinger", 105),
    ("bowl an in swinger", "inswinger", 108),
    ("bowl a reverse swing at one hundred and fifteen", "reverse swing", 115),
    ("bowl a bouncer", "bouncer", 118),
    ("bowl a leg break on a dusty pitch", "leg-break", 74),
    ("bowl an off break at seventy five", "off-break", 75),
    ("bowl an off cutter with the left arm", "off-cutter", 92),
]


@pytest.mark.parametrize("accent", ["en-us", "en-gb-x-rp"])
@pytest.mark.parametrize("said,name,speed", CASES)
def test_voice(tmp_path, said, name, speed, accent):
    from robowl import voice
    subprocess.run(["espeak-ng", "-v", accent, "-s", "130", "-w", tmp_path/"a.wav", said], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", tmp_path/"a.wav", "-ar", "16000", "-ac", "1", tmp_path/"b.wav"], check=True)
    d, _, arm = parse(voice.from_wav(tmp_path/"b.wav"))
    assert (d.name, d.speed) == (name, speed) and (arm == "left") == ("left" in said)
