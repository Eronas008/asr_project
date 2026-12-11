import json
from lmdecode import CharLM, beam_decode

vocab = json.load(open('vocab.json', encoding='utf-8'))
inv = {i: c for c, i in vocab.items()}
_lm = None

def init(path):
    global _lm
    _lm = CharLM(path)

def work(args):
    lp, alpha, beta, beam = args
    return beam_decode(lp, inv, _lm, alpha, beta, beam)

def work_nbest(args):
    lp, alpha, beta, beam, n = args
    return beam_decode(lp, inv, _lm, alpha, beta, beam, nbest=n)
