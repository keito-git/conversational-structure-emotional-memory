"""Next-speaker test (pilot_C_next_speaker) on EmoryNLP without the scenes that
overlap EmotionLines Friends."""
import r1_common as c
import pilot_C_next_speaker as cn


def load(name):
    return [(p, s, None) for p, s in c.load_turn("emorynlp_nodup")]


cn.tl.base.load = load
cn.run("emorynlp_nodup__turnfirst")
