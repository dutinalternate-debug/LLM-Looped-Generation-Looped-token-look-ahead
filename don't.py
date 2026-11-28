import os
os.environ["GOOGLE_CI_LOGGING"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.8"
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
os.environ["KERAS_BACKEND"] = "jax"
import py_compile
py_compile.compile("don't.py")
import gemma
from gemma import gm
import jax
# import jax.lax as lax
import jax.nn as nn
import jax.numpy as jnp
from jax import extend
# import spacy
from functools import partial
import qwix
# import numpy as np 
import time
from flax import nnx
import keras
import keras_hub as kh
import numpy as np

import orbax.checkpoint as orb

# np.set_printoptions(formatter={'float_kind': '{:0.4f}'.format})
jax.config.update("JAX_TRACEBACK_FILTERING".lower(), "off")
keras.config.set_floatx('bfloat16')
keras.config.disable_traceback_filtering()
dtype = jnp.bfloat16


# print("BACKEND AT CALL:", keras.backend.backend())

# print(dir(gemma))
# help(gemma)

# print(gm.__builtins__)
# print(gm.nn)
# print(gm.nn.Gemma4_E2B)

# sampler = gm.text.Gemma4Sampler
# model = gm.nn.Gemma4_E4B()
# weights = gm.ckpts.load_params(r"C:\Users\dutin\.cache\huggingface\hub\models--google--gemma-4-E4B-it")
# weights = gm.ckpts.load_params(gm.ckpts.CheckpointPath.GEMMA4_E4B_IT)
# weights = gm.ckpts.LoadCheckpoint(params)
# tokenizer = gm.text.Tokenizer()
# gm.text.ChatSampler
# gm.text.TopkSampling
# gm.text.Gemma4Tokenizer.plot_logits

# tokenizer = kh.tokenizers.Gemma4Tokenizer.from_preset("gemma4_4b")

# load_dotenv()
# HF_TOKEN = os.getenv("HF_TOKEN")
# login(token=HF_TOKEN)

# mod_id = "google/gemma-4-E2B-it"

# model = kh.models.Gemma4CausalLM.from_preset("hf://google/gemma-4-E2B-it", preprocessor=None)
# model.save_to_preset("./gemma4local")

print("jax:", jax.__version__, "devices:", jax.devices())
print("keras:", keras.__version__, "keras_hub:", kh.__version__)
# raise ValueError()

print('before model check') 
# model = kh.models.Gemma4CausalLM.from_preset(
#     "gemma4_instruct_2b",
#     preprocessor=None,
#     dtype=dtype
# )

standard_ckpt = orb.StandardCheckpointer()
rules = [
    qwix.QuantizationRule(
        weight_qtype=jnp.float8_e4m3fn,
        act_qtype=jnp.int8
    )
]
model_stime = time.time()
# model = kh.models.Gemma4CausalLM.from_preset(r"C:\Users\dutin\model\gemma4local", preprocessor=None, dtype=dtype)
model = gm.nn.Gemma4_E2B()
# model = qwix.quantize_model(model=model, provider=qwix.PtqProvider(rules=rules))
# save = nnx.state(model)

# standard_ckpt.save(r'C:\Users\dutin\model', save, force=True)
# standard_ckpt.wait_until_finished()
# # model.quantize("float8")
# # model.save_to_preset(r"C:\Users\dutin\model\gemma4_fl8")
model_etime = time.time()
print(model_etime - model_stime)
# raise ValueError()

print('after model check')

print('where am i')

# import gemma
# from gemma import gm
import spacy
import ml_dtypes

def convert(x):
    return jnp.asarray(x.numpy())

def keras_convert(x: dict):
    return {k: keras.ops.convert_to_numpy(v) if v is not None else None for k,v in x.items()}

weight = gm.ckpts.load_params(r'C:\Users\dutin\model\gemma-4-e2b-it\1')
print('w', weight.keys())

weight = {'params': weight}
# print('jax SUx', weight)
# raise ValueError()

# model = kh.models.Gemma4CausalLM.from_preset(
#     "gemma4_instruct_2b",
#     preprocessor=None,
# )

# model.save_weights("gemma4e2b.weights.h5")
# weight = model.layers
# weight = model.get_layer("gemma4_backbone")
# weight_8 = weight.layers[8].get_weights()
# weight_8_i = weight.layers[8]

# raise ValueError()
# btv = [convert(w.value) for w in weight.trainable_weights]
# bntv = [convert(w.value) for w in weight.non_trainable_weights]
# etv = [convert(w.value) for w in weight_8_i.trainable_weights]
# entv = [convert(w.value) for w in weight_8_i.non_trainable_weights]
# t_weights = weight.layers[14].get_weights()

# weight = {'backbone': weight,
#           'btv': btv,
#           'bntv': bntv,
#           'weights': weight_8,
#           'etv': etv,
#           'entv': entv}

# backbone = weight['backbone']
# bb_tv = weight['btv']
# bb_ntv = weight['bntv']
# eight = weight['weights']
# e_tv = weight['etv']
# e_ntv = weight['entv']
# weight = {'t_weights': jnp.array(t_weights),
#           'e_weights': jnp.array(e_weights)}


# weight = keras.ops.convert_to_tensor(weight)
# print(weight[0].value)
# print([(v.name, i) for i, v in enumerate(weight)])
# for i, w in enumerate(weight):
#     if "embedding" in w.name.lower():
#         print(f"Index {i} Name: {w.name} Shape: {w.shape}")
# weight = tuple(w.value for w in weight)
# print('WEIGHT', weight_8)
tokenizer = gm.text.Tokenizer.from_version(version=4)
# weight = tuple([w.value for w in weight])
vocab_size = int(tokenizer.vocab_size)
unraveled_vs = jnp.arange(vocab_size)
vocab_S = unraveled_vs[None, None, :]
print('vs', vocab_size, type(vocab_size))


nlp = spacy.load("en_core_web_sm")
def pos_tagger(string):
    if not string:
        return 0.0
    
    doc = nlp(string)
    last = doc[-1]
    pos_weight = {
        "PROPN": 1.0,
        'NOUN': 1.0,
        'ADJ': 0.7,
        'ADV': 0.7,
        'NUM': 0.7,
        'VERB': 0.5,
        'PRON': 0.3,
        'AUX': 0.2,
        'PART': 0.8,
        'INTJ': 0.2,
        'SCONJ': 0.2,
        'ADP': 0.2,
        'DET': 0.2
    }
    print('postagging yurrr', jnp.asarray(pos_weight.get(last.pos_, 0.0)))
    return jnp.asarray(pos_weight.get(last.pos_, 0.0)).astype(dtype)

def find_weights(weights):
    weighted = {}
    for i, v in enumerate(weights):
        weighted[i] = v.name
    print("WE", weighted)
    return weighted

# find_weights(weight)

def testing_prints(weights):
    print(weights)
    for i, layer in enumerate(weights.layers):
        print('index', i, 'layer', layer)

# testing_prints(weight)
# raise ValueError()

@jax.jit
def fast_dot(embed, weights):
    return embed @ weights

def encode(text, tokenizer: gm.text.Tokenizer):
    return tokenizer.encode(text, add_bos=False, add_eos=False)

# static_argnames=["text", "tokenizer"]

def decode(tensor: jax.Array | int, tokenizer: gm.text.Tokenizer):
    if not isinstance(tensor, jax.Array | int):
        tensor = jnp.asarray(list(tensor))
    # print(jnp.shape(tensor), jnp.ndim(tensor))
    decoded = tokenizer.decode(tensor)
    return decoded

def banned():
    global tokenizer
    # print(gm.text.Gemma4Tokenizer.special_tokens)
    ban = set(list(id.value for id in tokenizer.special_tokens))
    for i in range(tokenizer.vocab_size):
        try:
            d = decode(i, tokenizer)
            if 'unused' in d:
                ban.add(i)
            elif not d.strip():
                ban.add(i)
        except (UnicodeEncodeError, UnicodeDecodeError) as x:
            print('Failed ban', x)
            continue

    for i in (1, 106):
        if i in ban:
            ban.discard(i)
    new_line = encode(r'\n', tokenizer)
    print('nl', new_line)
    
    ban.discard(n for n in (new_line))
    print(ban)

    ban.add(int(103453))

    return ban

    # gm.text.Tokenizer.FORBIDDEN_TOKENS
    # gm.text.Tokenizer._add_custom_tokens
    # gm.text.Tokenizer.custom_tokens
    # gm.text.Gemma4Tokenizer.special_tokens
    # gm.text.Gemma4Tokenizer.custom_tokens
ban = banned()

@jax.jit
def forward_pass(inputs, weights):
    # hidden, _ = backbone.stateless_call(
    # bb_tv, bb_ntv, keras_convert(inputs), training=False
    # )
    # embed = hidden[:, -1:, :]
    # logits, _ = eight.stateless_call(
    #     e_tv, e_ntv, keras_convert(embed), training=False
    # )
    out = model.apply(weights, tokens=inputs)


    return out.logits
@partial
def logits_for_ids(ids, weights):
    # print('IDS', jnp.shape(ids), jnp.ndim(ids), jnp.ndim(weights))
    # t_weights = jnp.array(weights.layers[14].get_weights())
    ex_output = jnp.asarray(jnp.atleast_2d(jnp.array(ids)))
    # batch, seq = jnp.shape(ex_output)
    # ['audio_indices', 'audio_mask', 'audio_mel', 'audio_mel_mask', 'padding_mask', 'pixel_position_ids', 'pixel_values', 'position_ids', 
    # 'token_ids', 'vision_indices', 'vision_mask'], but it received 1 input tensors. Pass inputs as a dict, e.g. `layer({'audio_indices': ..., 'audio_mask': ..., 
    # 'audio_mel': ..., 'audio_mel_mask': ..., 'padding_mask': ..., 'pixel_position_ids': ..., 'pixel_values': ..., 'position_ids': ..., 'token_ids': ..., 'vision_indices': ..., 'vision_mask': ...})`.
    # input = {
    #     'token_ids': ex_output,
    #     'padding_mask': jnp.atleast_2d(jnp.ones_like(ex_output, dtype=jnp.bool)),
    #     'position_ids': jnp.arange(seq, dtype=jnp.int16)[None, :],
    #     "pixel_values": jnp.zeros((batch, 16, 2, 768), dtype=jnp.float32),
    #     "pixel_position_ids": jnp.zeros((batch, 1, 1, 2), dtype=jnp.int32),
    #     "vision_mask": jnp.zeros((batch, 1), dtype=jnp.bool),
    #     "vision_indices": jnp.zeros((batch, 1), dtype=jnp.int32),
    #     "audio_mel": jnp.zeros((batch, 1, 1, 128), dtype=jnp.float32),
    #     "audio_mel_mask": jnp.zeros((batch, 1, 1), dtype=jnp.bool),
    #     "audio_mask": jnp.zeros((batch, 1), dtype=jnp.bool),
    #     "audio_indices": jnp.zeros((batch, 1), dtype=jnp.int32),
    # }
    # print('ex_out', jnp.shape(ex_output))
    # raise ValueError('blank')
    # embed = jnp.asarray(weights['e_weights'][ex_output[-1]])
    # embed = jnp.take(weights['weights'], indices=ex_output[-1], axis=1)
    # print("PRE SETUP", jnp.shape(embed), jnp.shape(weights['e_weights']))
    # print('SETUP LFI', jnp.shape(embed), jnp.shape(weights['e_weights']))sh

    # raise ValueError('swap axes pls')
    # raise ValueError("SAY WHAT SYA WHAT")
    # return jnp.dot(embed, weights['t_weights']).astype(dtype)
    # print(fast_dot(embed, table).astype(dtype))
    # raise ValueError("????")
    # ex_output = {
    # "token_ids": ex_output,
    # "padding_mask": jnp.ones_like(ids),
    # }

    #UNPACK
    # # backbone = weights['backbone']
    # bb_tv = weights['btv']
    # bb_ntv = weights['bntv']
    # # eight = weights['weights']
    # e_tv = weights['etv']
    # e_ntv = weights['entv']

    logits = forward_pass(ex_output, weights)
    print('logits brokEN??', jnp.shape(logits))
    # logits = jnp.asarray(convert(logits))
    return logits[:, -1, :]

def logits_for_prompt(ids, weights):
    out = jnp.asarray(jnp.atleast_2d(jnp.array(ids)))
    logits = forward_pass(out, weights)
    return logits[:, :-1, :]

# @partial
# def logit_initialize(logits, temp=1.0, banned=ban):
#     logits = jnp.where(temp != 1.0, logits/temp, logits)
#     print(jnp.shape(logits))
#     if banned:
#         logits = logits.at[..., jnp.asarray(list(banned), dtype=jnp.int32)].set(-jnp.inf)

#     return logits



# fix the weights cause why need to global and why doesnt it slice at [8]
# @jax.jit(static_argnames=['tokenizer', 'text'])
# def encode(text: str, weights, tokenizer: gm.text.Tokenizer):
#     # weights = model.get_layer('gemma4_backbone')
#     # t_weights = jnp.array(weights.layers[14].get_weights())
#     # print(weights)
#     # print("THIS WORK?", jnp.shape(t_weights), jnp.ndim(t_weights))
#     output = tokenizer.encode(text, add_bos=False, add_eos=False)
#     output = jnp.asarray(output)
#     # k_output = jnp.expand_dims(jnp.array(output), axis=0)
#     # print(jnp.shape(k_output), k_output)
#     # # GET BACKBONE EMBEDDINGS FIND LAYER index 15 layer <Embedding name=per_layer_token_embedding, built=True>? index 8 layer <ReversibleEmbedding name=token_embedding, built=True>?
#     # print('vicious', weights.layers[8].get_weights())
#     # e_weights = weights.layers[8].get_weights()
#     # print("does it work?", jnp.asarray(e_weights, dtype=None)[k_output[-1]])
#     # u_weights = jnp.asarray(e_weights)
#     # embed = jnp.asarray(u_weights[k_output[-1][-1]])
#     # print('out shape', jnp.shape(k_output), k_output, jnp.ndim(k_output))
#     # print("setup", jnp.shape(jnp.asarray(e_weights, dtype=None)[k_output[-1]]), jnp.ndim(jnp.asarray(e_weights, dtype=None)[k_output[-1]]), jnp.shape(t_weights), jnp.ndim(t_weights), type(embed), type(t_weights))
#     # logits = jnp.dot(embed, t_weights)
#     # print(jnp.shape(logits), jnp.ndim(logits), type(logits), type(output))
#     logits = logits_for_ids(output, weights)
#     # logits = jnp.squeeze(logits, axis=3)
#     # print(extend.core.valid_jaxtype(logits),extend.core.valid_jaxtype(output))
#     print('return?')
#     return output, logits[-1, :, :].astype(dtype)

# REPLACE NAN TO NUM CAUSE THEYRE JIT TRACERS????
@jax.jit
def shannon(p):
    print('p shape', jnp.shape(p))
    # p = p.astype(jnp.float32)
    p_log_p = jnp.nan_to_num(p * jnp.log2(p), nan=0.0).astype(dtype)
    print('plp', jnp.shape(p_log_p))
    # jax.debug.print("plogp: {}", p_log_p[0:5], ordered=True)
    uncertainty = -jnp.sum(p_log_p, axis=-1, dtype=dtype)
    # jax.debug.print(ordered=True)("hmong: {}", uncertainty)
    print('haha', jnp.shape(uncertainty), uncertainty)
    return uncertainty.astype(dtype)

def cosine_sim(v, w):
    dot = jnp.dot(v, w)
    norm1 = jnp.linalg.norm(v)
    norm2 = jnp.linalg.norm(w)
    return dot / (norm1 * norm2)

def deviation(mean, a: dict):
    print(a.items(), mean)
    deviated = {k: v - mean for k, v in a.items()}
    print(deviated)
    return max(deviated, key=deviated.get)



    #Fix: DIms and batch for vmap
@jax.jit
def prompt_probs(logits):
    # print('labels', labels)
    # ids, logits = encode(prompt_text (_ids), weight, tokenizer)
    # print('shaped', jnp.shape(prompt_ids))
    # labels = prompt_ids[:-1]
    # print('labels', labels)
    # targets = prompt_ids[1:]
    # print(targets)
    # logits = logits_for_ids(tuple(labels), weight)
    # print('huh', jnp.shape(logits))
    # logits = jnp.swapaxes(logits, 1, 2)
    # raise ValueError('PROMPT PROBS SWAP AXES')

    # probs = jnp.swapaxes(probs, 0, 2)

    # print("might as well", jnp.shape(probs))

    # gather = jnp.take_along_axis(arr=probs, indices=jnp.array([[targets]]), axis=-1)

    # gather = probs.take(indices=rs_targets, axis=0).squeeze(0).squeeze(0)    
    
    # print('gather shapes woohoo', jnp.shape(gather), gather[:, 0, 0])
    # print(jnp.shape(logits))
    probs = jax.nn.softmax(logits, axis=-1)
    print('probs shape verify', jnp.shape(probs))
    # jax.debug.print('probs were up to 1?: {}', jnp.sum(probs, axis=-1))
    return probs

@partial
def prompt_full(prompt_ids):
    # labels = prompt_ids[:-1]
    targets = prompt_ids[1:]
    logits = logits_for_prompt(prompt_ids, weight)
    # logits = logit_initialize(logits)
    probs = prompt_probs(logits.astype(dtype))
    print('pro full', jnp.shape(probs))
    return targets, probs

# Shannon problems
@partial(jax.jit)
def scoring(ids, probs):
    """Probs is expected to be softmaxed"""
    global vocab_size
    print('probs and ids shape for isinstance', jnp.shape(probs), ids, jnp.shape(ids))
    print('copt this', probs[:5, :10])
    if jnp.ndim(probs) > 2:
        if jnp.size(probs, axis=-1) == 1:
            probs = probs.squeeze(-1)
        elif jnp.size(probs, axis=1) == 1:
            probs = probs.squeeze(1)
        elif jnp.size(probs, axis=0) == 1:
            probs = probs.squeeze(0)
        else:
            print('else state', jnp.shape(probs))
            raise ValueError("Shape size difference")

    print('id shapes for swap axes', jnp.shape(ids))
    # if jnp.size(ids) > 1:
        # ids = jnp.swapaxes(jnp.expand_dims(ids, axis=-1), 0, 1)
        # print('ids shape', jnp.shape(ids))
    ids = jnp.expand_dims(ids, axis=0)
    scoring_st = time.time()
    # print('my way and i did it properly', jnp.shape(ids), jnp.shape(probs))
    # print(ids, jnp.size(ids, axis=0))

    print('break', jnp.shape(ids), jnp.ndim(ids), jnp.shape(probs))
    # jax.debug.print(ordered=True)("probs: {x}", x=probs[:6, :25])
    try:
        id_probs = jnp.take(probs, indices=ids[0, :], axis=-1)
    except IndexError:
        print(jnp.shape(ids))
        raise IndexError('At Scoring')
    print(jnp.shape(id_probs))
    # jax.debug.print('easy, {x}', x=id_probs[:6, 0], ordered=True)
    # print('ids [probs] thenbreak', id_probs[:6, 0])
    # jax.debug.print('true or false: {x}', x=id_probs[:, 0, 0] in probs[:, 0])
    # jax.debug.print('tof2: {y}', y=id_probs[0, 0, :] in probs[:, 0])
    # return id_probs
    # raise ValueError()
    # print('pass?')
    uncertainty = shannon(probs)
    shannon_probt = time.time()
    print('shannon time', shannon_probt - scoring_st)
    # raise(RuntimeError('just fixing'))
    max_unc = jnp.log2(int(vocab_size))
    max_unct = time.time()
    print('no way a log base 2 fails in xla', max_unct - scoring_st)
    # print('pass max unc')
    certainty = 1.0 - (uncertainty/max_unc)
    print('types', type(certainty), type(uncertainty), type(max_unc))
    certt = time.time()
    print('pass certainty', jnp.shape(id_probs), jnp.shape(certainty))
    # return certainty
    # jax.debug.print('cert: {}', certainity[:10], ordered=True)
    # raise ValueError('test 321098019421240')
    # raise ValueError()
    if jnp.ndim(id_probs) > 1:
        score = id_probs[0, :] * certainty
    else:
        score = id_probs * certainty
    scoret2 = time.time()
    # print('sum', jnp.sum(score))
    print('scoret2 bench', scoret2 - certt)
    # raise TypeError('checking 124412421395123532')
    # print('pass score')
    return jnp.sum(score).astype(dtype)

# @partial(jax.jit)
# def dummy(ids, probs):
#     """Probs is expected to be softmaxed"""
#     global vocab_size
#     print('probs and ids shape for isinstance', jnp.shape(probs), ids, jnp.shape(ids))
#     print('copt this', probs[:5, :10])
#     if jnp.ndim(probs) > 2:
#         if jnp.size(probs, axis=-1) == 1:
#             probs = probs.squeeze(-1)
#         elif jnp.size(probs, axis=1) == 1:
#             probs = probs.squeeze(1)
#         elif jnp.size(probs, axis=0) == 1:
#             probs = probs.squeeze(0)
#         else:
#             print('else state', jnp.shape(probs))
#             raise ValueError("Shape size difference")

#     print('id shapes for swap axes', jnp.shape(ids))
#     # if jnp.size(ids) > 1:
#         # ids = jnp.swapaxes(jnp.expand_dims(ids, axis=-1), 0, 1)
#         # print('ids shape', jnp.shape(ids))
#     ids = jnp.expand_dims(ids, axis=0)
#     scoring_st = time.time()
#     # print('my way and i did it properly', jnp.shape(ids), jnp.shape(probs))
#     # print(ids, jnp.size(ids, axis=0))
#     jax.debug.print('ids: {}', ids)
#     jax.debug.print('probs: {}', probs)
#     print('break', jnp.shape(ids), jnp.ndim(ids), jnp.shape(probs))
#     # jax.debug.print(ordered=True)("probs: {x}", x=probs[:6, :25])
#     id_probs = jnp.take(probs, indices=ids[0, :], axis=-1)
#     jax.debug.print('ids probs: {}', id_probs)
#     print(jnp.shape(id_probs))
#     # jax.debug.print('easy, {x}', x=id_probs[:6, 0], ordered=True)
#     # print('ids [probs] thenbreak', id_probs[:6, 0])
#     # jax.debug.print('true or false: {x}', x=id_probs[:, 0, 0] in probs[:, 0])
#     # jax.debug.print('tof2: {y}', y=id_probs[0, 0, :] in probs[:, 0])
#     # return id_probs
#     # raise ValueError()
#     # print('pass?')
#     uncertainty = shannon(probs)
#     shannon_probt = time.time()
#     print('shannon time', shannon_probt - scoring_st)
#     # raise(RuntimeError('just fixing'))
#     max_unc = jnp.log2(int(vocab_size))
#     max_unct = time.time()
#     print('no way a log base 2 fails in xla', max_unct - scoring_st)
#     # print('pass max unc')
#     certainty = 1.0 - (uncertainty/max_unc)
#     jax.debug.print('working it out: {}', certainty)
#     print('types', type(certainty), type(uncertainty), type(max_unc))
#     certt = time.time()
#     print('pass certainty', jnp.shape(id_probs), jnp.shape(certainty))
#     # return certainty
#     # jax.debug.print('cert: {}', certainity[:10], ordered=True)
#     # raise ValueError('test 321098019421240')
#     # raise ValueError()
#     score = id_probs[:, 0] * certainty
#     jax.debug.print('asean: {}', id_probs)
#     return jnp.sum(score)
#     scoret2 = time.time()
#     # print('sum', jnp.sum(score))
#     print('scoret2 bench', scoret2 - certt)
#     # raise TypeError('checking 124412421395123532')
#     # print('pass score')
#     return jnp.sum(score).astype(dtype)

# ONLY GONNA USE SUBTRACTION OK
# def subtract(tk_score, ntk_score, reward):
#     score = tk_score - ntk_score

#     if score < 0.0:
#         reward += 1 

#     elif 0.0 <= score <= 0.2:
#         reward += 0

#     elif score > 0.2:
#         reward -= 1

#     else: 
#         raise ValueError('WHAT THE HELL')

#     return reward

# def prompt_score(ps, ts, nts, reward):
#     combined_score = ts + nts

#     score = 2 * ps - combined_score
    
#     if score > 0:
#         reward += 1.0

#     elif 0 <= score <= 0.2:
#         reward += 0
    
#     else:
#         reward -= 1.0

#     return reward

def each_scoring(pmpt_score, tk_score, ntk_score):
    reward = 0
    def subtract(tk_score, ntk_score, reward):
        score = tk_score - ntk_score

        if score < 0.0 :
            reward += 1.0

        elif 0.0 <= score <= 0.2:
            reward += 0.0

        elif score > 0.2:
            reward -= 1.0

        else: 
            raise ValueError('WHAT THE HELL')

        return reward

    def prompt_score(ps, ts, nts, reward):
        combined_score = ts + nts

        score = 2 * ps - combined_score
        
        if score > 0:
            reward += 1.0

        elif 0 <= score <= 0.2:
            reward += 0
        
        else:
            reward -= 1.0

        return reward

    reward = subtract(tk_score=tk_score, ntk_score=ntk_score, reward=reward)

    reward = prompt_score(ps=pmpt_score, ts=tk_score, nts=ntk_score, reward=reward)

    return reward

@jax.jit(static_argnames=['k'])
def top_k_sampler(logits, k, temp=1.0, banned=list(ban)):
    global vocab_S
    """
    Probabilities are softmaxed
    """
    logits = jnp.where(temp != 1.0, logits/temp, logits)
    print('shaped', jnp.shape(logits))
    if jnp.ndim(logits) > 2:
        logits = logits.squeeze(0)
    if banned is not None:
        logits = logits.at[..., list(banned)].set(-jnp.inf)

    print(jnp.shape(logits))

    k = min(k, jnp.size(logits[0]))

    # print('topk internal setup', jnp.shape(logits), k)
    probs, indicies = jnp.top_k(logits.astype(dtype), k, axis=1)
    print("SHOULDNT BE THE SLOW PART")
    nt = time.time()
    # print(indicies)
    # print('what the', jnp.shape(probs), jnp.shape(indicies))
    # print('vocab s', jnp.shape(vocab_size), type(vocab_S))
    # print('take setup', jnp.ndim(vocab_S), jnp.ndim(indicies))
    # indicies = jnp.take_along_axis(vocab_S, indicies.swapaxes(1, 2), axis=-1)
    # print('take', type(indicies))
    # print(jnp.shape(probs))
    # raise ValueError("SWAP AXES TOP K")
    probs = nn.softmax(probs, -1)
    nnt = time.time()
    print(nnt - nt)


    return probs.astype(dtype), indicies.astype(jnp.int32)

# @jax.jit(static_argnames=['n_try'])
# def averages_step(logits, n_try, banned=ban):
#     probs, ids = top_k_sampler(logits, n_try, banned=list(ban))
#         #FIX: there is a banned
#     return ids, probs
    #     averages[i] = each_scoring(prompt_score, token_scores, ntk_score)
    # return averages

@jax.jit
def quick_t_score(val_logits, value):
    token_score = scoring(jnp.asarray([val_logits]), nn.softmax(value))
    return token_score.astype(dtype)

def average_greedy(generation, n_token_foward, prompt_score, token_scores: dict, n_try, temp=1.0):
    global ban
    branched_scores = {}
    print('tscores', token_scores)
    for token, it_score in token_scores.items():
        print('shape', jnp.shape(generation))
        container = [(jnp.concat([jnp.asarray(generation), jnp.asarray([token])], axis=-1), 0.0)]
        for _ in range(n_token_foward):
            new = []
            for context, score in container:
                averages = {}
                logits = logits_for_ids(context, weight)
                score_probs = nn.softmax(logits, axis=-1)
                print(jnp.shape(logits), type(logits))
                probs, ids = top_k_sampler(logits, n_try, banned=list(ban))
                print('chu list', jnp.squeeze(ids, axis=0).tolist())
                for i in jnp.squeeze(ids, axis=0).tolist():
                    print(scoring(jnp.asarray([i]), score_probs))
                    ntoken_score = jnp.asarray(scoring(jnp.asarray([i]), score_probs).astype(dtype)).item()
                    print('tscore', ntoken_score)
                    averages[i] = each_scoring(prompt_score, it_score, ntoken_score)
                    # averages[i] = jnp.asarray(scoring(jnp.asarray([i]), probs)).tolist()
                print('avg', averages)
                # raise ValueError()
                # for i, n in set_this:
                #     v = each_scoring(prompt_score, it_score, float(n.item()))
                #     averages[i] = float(v) 

                # probs, ids = top_k_sampler(logits, n_try, banned=ban)
                # #FIX: there is a banned
                # for ind, i in enumerate(ids):
                #     ntk_score = scoring(jnp.asarray(ind), probs)
                #     averages[i] = each_scoring(prompt_score, token_scores, ntk_score)
                mean = sum(averages.values()) / len(averages)
                chosen = deviation(mean, averages)
                score = mean + score
                print('score', score)
                # raise ValueError('vex')
                context = jnp.concat([context, jnp.asarray([chosen])], axis=-1)
                new.append([context, score])
            container = new
            print(container)
            print(container[0][0])
            #fix val log indexing
            val_logits = container[0][0].tolist()[-1]
            print(val_logits)
            value = logits_for_ids(val_logits, weight)
            token_score = quick_t_score(val_logits, value).item()
            print('val log token scoring', token_score)
        branched_scores[token] = container[0]
        print(branched_scores)
        #fix indexing
    print(branched_scores.items())
    # raise TypeError()
    max_b = max(branched_scores.items(), key=lambda v: v[1][1])
    print('max b ', max_b)
    chosen_branch = branched_scores[max_b[0]][0]
    print('cb', chosen_branch)
    print(jnp.shape(generation))
    # raise ValueError()
    length = jnp.size(generation, -1)
    get = chosen_branch[length:]
    return get

# @partial
# @jax.jit
def concat_no_trace(x, y, axis):
    return jnp.asarray(jnp.concat([x, y], axis=axis))

def tolist_no_trace(tracer_or_sequence):
    return tracer_or_sequence.tolist()

# @jax.jit(static_argnames=['prompt'])
def step_prompt(prompt):
    # logits = logits_for_ids(prompt, weight)
    sptime8 = time.time()
    p_ids, pp_logits = prompt_full(tuple(prompt))
    # print('sum', jnp.sum(pp_logits, axis=-1))
    print(p_ids[:5], jnp.shape(pp_logits), pp_logits[0, :14, :25])
    sptime9 = time.time()
    print('sptimes', sptime9 - sptime8)
    return p_ids, pp_logits

@jax.jit
def step_prompt_2(p_ids, pp_logits):
    # print('pids in s[p]', p_ids)
    # prompt_score, u = scoring(jnp.asarray(p_ids), pp_logits.astype(dtype))
    prompt_score = scoring(jnp.asarray(p_ids), pp_logits)
    return p_ids, pp_logits, prompt_score

@jax.jit(static_argnames=['k'])
def step_predict_this(predict_this, k, temp=1.0):
    print('exit -1')
    if jnp.ndim(predict_this) < 3:
        predict_this = jnp.expand_dims(predict_this, 0)
    probs, indicies = top_k_sampler(predict_this, k, temp)
    print('exit')
    return probs, indicies

def step_token_setup(so_far_gen, token):
    current = jnp.concat([jnp.asarray(so_far_gen), jnp.atleast_1d(jnp.array(token))], axis=-1)
    logits = logits_for_ids(current, weight)
    return logits

@jax.jit
def step_token_score(logits, token):
    print('IOWN U', type(logits), type(token))
    probs = nn.softmax(logits, axis=-1)
    print('sts shape', jnp.shape(probs))
    token_score = scoring(jnp.asarray([token]), probs)
    return token_score
   
# @partial(jax.jit, static_argnames=['tokenizer', 'max_n_tokens', 'n_tokens_fwd', 'text', 'k', 'temp'])
def candidates(tokenizer: gm.text.Tokenizer, text, max_n_tokens: int, n_tokens_fwd: int, k, temp=1.0):
    start_time = time.time()
    global weight
    prompt = encode(text, tokenizer)
    encodet = time.time()
    print('encode time', encodet - start_time)
    # fix logits logic
    p_ids, pp_logits = step_prompt(tuple(prompt))
    print(pp_logits[:, 0, 0].tolist(), jnp.sum(pp_logits, axis=-1))
    c_t23 = time.time()
    p_ids = [int(p) for p in list(p_ids)]
    pids391t = time.time()
    print('pids time', pids391t - c_t23)
    p_ids, probs, prompt_score = step_prompt_2(p_ids, pp_logits)
    # (prompt_score[:, :, 0].tolist() in probs[:, :].tolist()), (prompt_score[0, :, :].tolist() in probs[:, :].tolist())
    # , prompt_score[:, 0].tolist(), any(x in probs[0, :, 0].tolist() for x in prompt_score[:, 0].tolist()), any(x in probs[0, :, 0].tolist() for x in prompt_score[0, :].tolist())
    print('u', jnp.shape(prompt_score), jnp.shape(probs))
    print(prompt_score.tolist())
    # raise ValueError()

    sptime = time.time()
    print('sp time', sptime - start_time)
    # print('p socre', prompt_score[-1].item())
    # logits = logits_for_ids(prompt, weight)
    # print('hello did it return?', jnp.shape(logits), jnp.dtype(logits), type(prompt), type(logits))
    # #FIX:
    # # ni_prompt = jnp.array(prompt)
    # print('prompt probs setup', prompt, type(prompt))
    # p_ids, pp_logits = prompt_full(tuple(prompt))
    # p_ids = [int(p) for p in list(p_ids)]
    # print(p_ids)
    # # prompt_score = partial(scoring, p_ids, pp_logits.astype(dtype))
    # prompt_score = scoring(p_ids, pp_logits.astype(dtype))

    gen_response = []
    # gen_2d = jnp.array(gen_response)
    # print('sfg setup', prompt, gen_response, type(prompt), type(gen_response))
    if all(x.isspace() for x in gen_response):
        so_far_gen = prompt
    else:
        so_far_gen = jnp.concat(prompt, jnp.array(gen_response), axis=-1)

    mid_Time = time.time()
    print('mt', mid_Time - start_time)

    # print('sofARGen', so_far_gen, jnp.shape(so_far_gen))
    # print(decode(so_far_gen, tokenizer))

    for _ in range(max_n_tokens):
        print('enter')
        end_seq = False
        t = time.time()
        print(t)
        predict_this = logits_for_ids(so_far_gen, weight)
        probs, indicies = step_predict_this(predict_this, k, temp)
        print(' ind', indicies)
        print('enter 2')
        indicies = jax.device_get(indicies[0, :]).tolist()
        print(indicies)
        t = time.time()
        print(t, indicies)
        # predict_this = logits_for_ids(so_far_gen, weight)
        # if jnp.ndim(predict_this) < 3:
        #     predict_this = jnp.expand_dims(predict_this, 0)
        # print('topk setup', jnp.ndim(predict_this))
        # probs, indicies = top_k_sampler(predict_this, k, temp=1.0)
        # # probs = nn.softmax(probs, axis=-1)
        # print('probhs and indicies', jnp.shape(indicies), jnp.shape(probs))
        # print(indicies)
        # # raise ValueError('just fixiNG GET OUT')
        # print('token ids', [tolist_no_trace(i) for i in indicies])
        # # raise ValueError('just fixing no main characters')
        scores = {}

        end_of_turn = tokenizer.special_tokens.END_OF_TURN
        c_time = time.time()
        print('CTIME', c_time - t)
        # print('indicies', jnp.shape(indicies), indicies)
        for token in indicies:
            d_token = decode(token, tokenizer)
            if token == end_of_turn or d_token == '<turn|>' or '<turn|>' in d_token:
                end_seq = True
            print('if failed ban it:', token)
            d_time = time.time()
            print(d_time-c_time)
            # EXTREMELY SLOW !!! 42.806978940963745

            print('dtoken', d_token)
            # raise TimeoutError("NADNSDPm")
            # print('type', type(token), type(so_far_gen))
            # current = jnp.concat([so_far_gen, jnp.atleast_1d(jnp.array(token))], axis=-1)
            # logits = logits_for_ids(current, weight)
            # probs = nn.softmax(logits, axis=-1)
            # token_score = scoring(token, probs)
            tok_log = step_token_setup(so_far_gen, token)
            token_score = step_token_score(tok_log, token)
            print(token_score.tolist())

            print('ts AHHAHAHAH', token_score)
            # raise TypeError('checking 124rq839wy9fe8yh')


            if pos_tagger(d_token) >= 0.3:
                scores[token] = token_score
                activate = True

            else: 
                if token_score >= 0.7:
                    gen_response.append(token)
                    so_far_gen = jnp.concat([so_far_gen, jnp.asarray([token])], axis=-1)
                    activate = False
                    print(d_token, 'break???')
                    break

                else:
                    scores[token] = float('-inf')
                    activate = True
                    continue

        if end_seq:
            activate = False
            break

        elif activate:
            print('scores', scores)
            # raise ValueError("PAUSE SEQUENCESTEP")
            response = average_greedy(so_far_gen, n_tokens_fwd, prompt_score, scores, k, temp)
            print(response)
            gen_response.append(response.tolist())
            print(gen_response, jnp.shape(so_far_gen), jnp.shape(response))
            so_far_gen = jnp.concatenate([jnp.asarray(so_far_gen), jnp.asarray(response)])
    
    user_response = []
    for i in range(len(gen_response)):
        user_response.append(decode(gen_response[i], tokenizer))
    print(user_response)
    return

def chat_template(instructions: str | None, text: str) -> str:
    if instructions != None:
        prompt = f"""
        <|turn>system
        <|think|>
        {instructions.strip()}
        <channel|>
        <turn|>
        <|turn>user
        {text.strip()}
        <turn|>
        <|turn>model
        """

    else:
        prompt =  f"""
        <turn|>
        <|turn>user
        {text.strip()}
        <turn|>
        <|turn>model
        """

    return prompt
    

text = "Tell me a little bit about yourself in 2 sentences."
instructions = "You are a helpful assistant. Reply in plain text with no HTML tags, headers, or special text formattings. If you need to use a blockquote, replace it with bullet points."
prompt = chat_template(instructions=instructions, text=text)
candidates(tokenizer, prompt, 100, 5, 3, 1)    