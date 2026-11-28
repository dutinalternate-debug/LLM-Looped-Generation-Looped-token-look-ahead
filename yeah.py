import py_compile
py_compile.compile('yeah.py')
import sys
import os
import torch
import torch.nn.functional as f
import torch.nn as nn
import torch.optim as optim
import spacy
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from huggingface_hub import login
import accelerate
import time
from dotenv import load_dotenv
print('hello?')

sys.stdout.reconfigure(encoding='utf-8')
torch.set_printoptions(sci_mode=False)

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
login(token=HF_TOKEN)


mod_id = "google/gemma-4-E2B-it"
config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
)
tokenizer = AutoTokenizer.from_pretrained(mod_id)
model = AutoModelForCausalLM.from_pretrained(
    mod_id, quantization_config=config, device_map='auto'
)

device = torch.device("cuda" if torch.cuda.is_available() else 'cpu')
model = model.to(device)

nlp = spacy.load("en_core_web_sm")

def pos_tagging(token):
    if not token or not token.strip():
        print(token)
        return -1.0
    doc = nlp(token)

    last_token = doc[-1]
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
    return float(pos_weight.get(last_token.pos_, 0.0))

def shannon(p):
    # p = f.softmax(logits, dim=-1)
    # log_p = f.log_softmax(logits, dim=-1)
    print('shannon', p.shape)
    p_log_p = torch.nan_to_num(p * torch.log2(p), nan=0.0)
    print('plp', p_log_p.shape, p_log_p[-1])
    uncertainty = -torch.sum(p_log_p, dim=-1)

    return uncertainty

def abs_deviations(mean, vals: dict):
    dev = {}
    for token, num in vals.items():
        dev[token] = num - mean

    chosen = max(dev, key=dev.get)

    return chosen


def tokenize(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors='pt', return_offsets_mapping=True, add_special_tokens=False)
    input_ids = inputs['input_ids']
    
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

        raw_logits = outputs.logits

        embeddings = outputs.hidden_states[-1]

    print('logits', raw_logits.shape)

    return input_ids, embeddings, raw_logits[0, -1, :]

def decode(decoder, next):
    # print('next', type(next))
    # print(next)
    def decode_for_int(decoder, next):
        return decoder.decode(next, skip_special_tokens=True)
        # print('val type', type(val))

    def decode_for_list(decoder, next):
        return decoder.batch_decode(next, skip_special_tokens=True)

    if isinstance(next, int) or type(next) is int:
        return decode_for_int(decoder, next)

    elif isinstance(next, list) or type(next) is list:
        return decode_for_list(decoder, next)

    else:  
        return decoder.decode(next.tolist(), skip_special_tokens=True)
        # print('val type', type(val))

eos = tokenizer.eos_token_id

end_of_turn = tokenizer.convert_tokens_to_ids("<turn|>")
print('eot:', end_of_turn)

def banned_ids(tokenizer, id1=None, id2=None, id3=None):
    # tokenizer.add_special_tokens({'additional_special_tokens': ['<|turn>']})
    # model.resize_token_embeddings(len(tokenizer))

    # tokenizer.sot_token = '<|turn>'
    # tokenizer.sot_token_id = tokenizer.convert_tokens_to_ids('<|turn>')

    banned = set(tokenizer.all_special_ids)
    print("SIZE", tokenizer.vocab_size)

    for i in range(tokenizer.vocab_size):
        d = decode(tokenizer, i)
        if "unused" in d:
            banned.add(i)
        elif not d.strip():
            banned.add(i)

    for id in [id1, id2, id3]:
        print('ID UNBAN', id)
        try:
            convert_id = int(id)
            banned.discard(convert_id)
        except (TypeError, ValueError):
            print('DIDNT PASS', id)
            pass


    print('banned rq', banned)

    return banned

banned_toks = banned_ids(tokenizer, id1=eos, id2=end_of_turn)

def logits_for_ids(ids: torch.tensor, model):
    # print('shape', ids.shape)
    # print('inputs', ids)
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)

    with torch.no_grad():
        outputs = model(ids)
        raw_logits = outputs.logits
    print('logits for ids', raw_logits.shape)

    return raw_logits[:, -1, :]

def probs_for_prompt(prompt_ids):
    if prompt_ids.dim() == 1:
        prompt_ids = prompt_ids.unsqueeze(0)

    with torch.no_grad():
        outputs = model(prompt_ids)
        logits = outputs.logits[0, :-1, :]
        predictions = prompt_ids[0, 1:]
        print('predict shape', predictions.shape)

    probs = f.softmax(logits, dim=-1)
    # gather_targets = probs.gather(dim=1, index=predictions.unsqueeze(0)).squeeze(0)

    return predictions, probs

def scoring(ids, probs):
    """
    Probs is expected to be softmaxed. Run f.softmax on logits
    """
    # if not isinstance(ids, torch.Tensor):
    # ids = torch.tensor(ids).view(1, ids)
    
    print(f"probs shape: {probs.shape}, ids value: {ids}, type id: {type(ids)}")
    print('prob shape', probs.shape, probs[:5, :10])
    
    # ids = torch.clamp(ids, min=0, max=None)

    if not isinstance(ids, torch.Tensor):
        ids = torch.tensor(ids)
        if ids.ndim == 0:
            ids = ids.unsqueeze(0).unsqueeze(0)
        elif ids.ndim == 1:
            ids = ids.unsqueeze(0)

        ids = ids.long()
        print('ids.shape', ids.shape)
        print('passed 1', ids.ndim, probs.ndim)

    elif isinstance(ids, torch.Tensor):
        if ids.ndim == 2 and ids.shape[-1] > 1:
            ids = ids[:, -1:]

        elif ids.ndim == 1:
            ids = ids.unsqueeze(0)

        elif ids.ndim == 0:
            ids = ids.unsqueeze(0).unsqueeze(0)

        print('passed 2', ids.ndim, probs.ndim)

    print('ids', ids, ids.shape)
    print('probs', probs, probs.shape)

    token_probs = torch.gather(probs, dim=-1, index=ids)
    print(token_probs.shape, token_probs[0, :5])

    uncertainty = shannon(probs)
    print('unc', uncertainty, probs.shape[-1], uncertainty.shape)
    max_unc = torch.log2(torch.tensor(probs.shape[-1]))
    
    certainty = 1.0 - (uncertainty/max_unc)
    print(certainty)
    # raise ValueError('daasddsa')
    # print(token_probs.shape, certainty.shape)
    print(certainty.shape, certainty.ndim)
    print(token_probs.shape, token_probs.ndim)
    score = token_probs * certainty
    # raise ValueError('daasddsa')

    print('scored it', score.sum().item())
    return score.sum().item()

def auto_input(method: str, token_score, new_token_score, reward):
    print('token_s', token_score, type(token_score), 'nts', new_token_score, type(new_token_score))

    token_score = float(token_score)
    new_token_score = float(new_token_score)

    if method == 'subtract':
        token_to_new_token = token_score - new_token_score
        print('ttnt', token_to_new_token)

        if token_to_new_token < 0:
            reward += 1.0

        elif 0.0 <= token_to_new_token <= 0.2:
            reward += 0

        else:
            reward -= 1.0

    elif method == 'ratio':
        token_to_new_token = token_score / new_token_score

        if 0.5 < token_to_new_token <= 1.0 :
            reward += 1.0

        elif 0.5 <= token_to_new_token <= 0.0:
            reward -= 1.0

        else:
            reward += 0.0
            print('something broke')

    #slower
    elif method == 'threshold':
        threshold = 0.4
        token_passed = token_score > threshold
        new_token_passed = new_token_score > threshold

        if token_passed == True and new_token_passed == True:
            reward += 1.0

        elif token_passed == True and new_token_passed == False:
            reward -= 1.0

        elif token_passed == False and new_token_passed == True:
            reward += 0.5

        else:
            reward -= 1.5

    else:
        reward += 0

        raise ValueError('methods: subtract, ratio, threshold')

    return reward

def to_prompt(prompt_score, new_token_score, token_score, reward):

    combined_scores = token_score + new_token_score

    score = 2 * prompt_score - combined_scores

    if score > 0:
        reward += 1.0

    elif 0 <= score <= 0.2:
        reward += 0
    
    else:
        reward -= 1.0

    return reward

def each_scoring(token_score, new_token_score, prompt_score, method: str):
    # FIX
    reward = 0.0

    reward = auto_input(method, token_score, new_token_score, reward)

    print('ckpt 1', reward)

    reward = to_prompt(prompt_score, new_token_score, token_score, reward)

    print('ckpt 2', reward)

    return reward

def topk_prob(raw_logits: torch.tensor, k: int, temp_scale: float, banned):
    if temp_scale != 1.0:
        raw_logits = raw_logits / temp_scale

    if banned:
        raw_logits = raw_logits.clone()
        raw_logits[..., list(banned)] = float('-inf')

    k = min(k, raw_logits.size(-1))

    top_k, ids = torch.topk(raw_logits, k, dim=-1)
    # print('topk shape:', top_k.shape)
    topk_probs = f.softmax(top_k.float(), dim=-1)

    print('tk shape', top_k.shape, ids, top_k)
    return topk_probs, ids

def nucleus_sampling(logits: torch.tensor, p: float, temp: float, n_try, banned):
    if temp != 1.0:
        logits = logits / temp

    if banned:
        logits = logits.clone()
        logits[..., list(banned)] = float('-inf')

    # p = min(p, )
    sorted_probs, sorted_index = torch.sort(logits, descending=False, dim=-1)
    probs = f.softmax(sorted_probs, dim=-1)
    print('LSHAPE', len(probs.squeeze(0).squeeze(0).tolist()))
    print('SORTED PROBS', sorted_probs)
    # probs_test = probs.detach().cpu().tolist()
    # with open("see.text", 'w') as file:
    #     file.write(str(probs_test))

    cumsum = torch.cumsum(probs, dim=-1)
    # print('cumsum', cumsum.ndim)
    prob_to_remove = cumsum.unsqueeze(0) > p
    prob_to_remove = f.pad(prob_to_remove[..., :-1], pad=(1, 0), mode='constant', value=False)

    # print('PROB TO REMOVE', prob_to_remove, prob_to_remove.ndim)
    # print('sorted probs', sorted_probs.ndim)
    sorted_probs = sorted_probs.unsqueeze(0)

    sorted_probs[prob_to_remove] = float('-inf')

    new_softmax = f.softmax(sorted_probs, dim=-1)
    print('new sftmax', new_softmax, new_softmax.shape[-1])
    chosen = torch.multinomial(new_softmax.squeeze(0), num_samples=n_try, replacement=False)
    print('ntry chosen test', chosen, decode(tokenizer, chosen))
    # print('checkpont 4', chosen.ndim, sorted_index.ndim, sorted_probs.squeeze(0).ndim)
    final_indicies = torch.gather(sorted_index, dim=-1, index=chosen)
    final_probs = torch.gather(sorted_probs.squeeze(0), dim=-1, index=chosen)
    print('probs', final_probs, decode(tokenizer, final_indicies))
    return final_indicies, final_probs

def repitition_penalty(logits: torch.tensor, current_gen_text: torch.tensor, penalty):
    # print('check 1')
    if penalty == 1.0:
        return logits

    penalized_logits = logits.clone()
    # print(penalized_logits.ndim)
    unique = torch.unique(current_gen_text[:, :])
    # print('check 2')
    penalties = torch.where(
        penalized_logits[:, unique] > 0,
        penalized_logits[:, unique] / penalty,
        penalized_logits[:, unique] * penalty
    )

    penalized_logits[:, unique] = penalties
    # print('check 3')
    return penalized_logits

def prompt_test(text, tokenizer, model: AutoModelForCausalLM):
    inputs = tokenizer(text, return_tensors='pt').to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=100, do_sample=True, top_k=50, temperature=0.9, repetition_penalty=1.2, no_repeat_ngram_size=3, pad_token_id=tokenizer.eos_token_id)
    val = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return val
# print(prompt_test(prompt, tokenizer, model))

def Loss_Func(sequence, optm: optim.Optimizer, func: nn.Module, epochs=5):
    scaler = torch.amp.GradScaler(device="cuda")
    global model
    inputs = sequence[:, :-1]
    inputs = inputs.to(device)
    targets = sequence[:, 1:]
    targets = targets.to(device)
    model.train()
    for _ in range(epochs):
        optm.zero_grad(set_to_none=True)
        out = model(inputs)
        logits = out.logits
        inputs_NEW, targets = logits.view(-1, logits.size(-1)), targets.view(-1)
        loss = func(inputs_NEW, targets)
        scaler.scale(loss).backward()
        scaler.step(optm)
        scaler.update()
    model.eval()
    pass


def generate(logits, k, temp, p=None, text=None, sampling_method=None, banned=None):
    if sampling_method is None or sampling_method == 'top k':
        probs, vocab_id = topk_prob(logits, k, temp, banned)
        tokens_to_try = vocab_id.squeeze(0)
        print('tokens_to_try', tokens_to_try, probs)
        print('decoded tokens', decode(tokenizer, tokens_to_try))
        return tokens_to_try, probs
    if sampling_method == "top p":
        # since only non rep uses top p then penalty auto applied
        logits = repitition_penalty(logits, text, penalty=1.05)
        print('logits', logits)
        indicies, probs = nucleus_sampling(logits, p, temp, k, banned)
        return indicies, probs
    
def greedy_ahead(text: torch.tensor, n_tokens_fw, target_score: torch.tensor, scores: dict, n_try, temp):
    print('scores 2:', scores)
    chosen = max(scores, key=scores.get)
    chosen_val = scores[chosen]
    # print(type(chosen))
    chosen = torch.tensor([[chosen]]) 

    # print('chosen shape', chosen.shape)
    # print(type(chosen), chosen)
    # print('text', text, text.shape)
    container = [(torch.cat((text, chosen), dim=-1), 0.0)]
    print('first current:', decode(tokenizer, container[0][0]))
    # print('contain 0:', container)
    for _ in range(n_tokens_fw):
        next = []
        # print('contain 1:', container)
        for context, score in container:
            print('context is being printed!', decode(tokenizer, context))
            # print(context, 'score', score)
            # fix: need logits instead of ids
            logits = logits_for_ids(context, model)
            new_k, probs = generate(logits, n_try, temp, banned=banned_toks)
            print('newk', new_k)
            for i in new_k:
                print('new_k token', decode(tokenizer, i))
                print('check score', score)
                scores = scoring(i, f.softmax(logits))
                print('haha', scores)
                reward = each_scoring(chosen_val, scores, target_score, 'subtract')
                print('reward', reward)
                branch_score = score + reward
                print('branched SCORE', branch_score)
                if i.ndim != 2:
                    i = i.view(1, 1)
                # print('c shape', context.shape, i.shape)
                new_context = torch.cat((context, i), dim=-1)
                print('new c:', decode(tokenizer, new_context))
                next.append([new_context, branch_score])
                print('next', next)
        # PROBABLY A LOGIC ERROR HERE UNDER THIS > FIX IT > NVM THERE ISNT
        container = [max(next, key=lambda value: value[1])]
        print('container 1', container)
        val = container[0][0][0, -1:].item()
        print(val)
        val_lgt = logits_for_ids(container[0][0], model)
        val_lgt = f.softmax(val_lgt, dim=-1)
        print(val_lgt)
        chosen_val = scoring(val, val_lgt)
        print(chosen_val)
        print('container', container)
        print('current:', decode(tokenizer, container[0][0]))
        # print('contain', container)
        # print(type(container[0]), list(container[0][0]))
        # print(decode(tokenizer, list(container[0][0])))
    
    tokens = container[0][0]
    print('10231', tokens)
    length = text.shape[1]

    tokens = tokens[:, length:]
    print('20231', tokens)

    return tokens

    # chosen_dict = branched_scores[chosen]
    # greedy_chosen_branch = max(chosen_dict, key=chosen_dict.get)
    # full_chosen = torch.cat((chosen, greedy_chosen_branch), dim=0)
    # return chosen, full_chosen


def non_repetitive(text, n_token_fwd, scores: dict, n_try, temp, p):
    results = {}

    for token, _ in scores.items():
        token_tensor = torch.tensor([[token]])
        context = torch.cat((text, token_tensor), dim=-1)

        for _ in range(n_token_fwd):
            context_logits = logits_for_ids(context, model)
            print('contex', context_logits)
            indicies, probs = generate(context_logits, n_try, temp, p, context, sampling_method="top p")
            print('in, pr', indicies, probs, len(indicies), len(probs))
            dictdicies = {k: v for k, v in zip(indicies.squeeze(0).tolist(), probs.squeeze(0).tolist())}
            print('dd', list(dictdicies.keys()))
            # listdicies look liek this FIX: [[[1, 2, 3]]]
            print("ld", dictdicies, decode(tokenizer, list(dictdicies.keys())))
            print('lengthdicies', len(dictdicies))
            # random = torch.randint(0, len(listdicies), size=(1,)).item()

            # chosen = listdicies[random]
            # print('huh', chosen)
            # print('CHOSEN', decode(tokenizer, chosen))
            # print('LOLTEX', context.dim(), torch.tensor([[chosen]]).dim())
            print('dict_items', len(dictdicies))
            chosen = max(*dictdicies, key=dictdicies.get)
            print('chosen type', type(chosen))
            context = torch.cat((context, torch.tensor([[chosen]])), dim=-1)


        results[token] = context
    print('len test', len(results))
    # print('TESTING', list(results.values())[0].squeeze(0).tolist())
    # print('YEAH', decode(tokenizer, list(results.values())[0].squeeze(0).tolist()))
    just_random = torch.randint(0, len(scores), size=(1,)).item()
    list_of_paths = list(results.values())
    print('LOP', list_of_paths)
    for seq in list_of_paths:
        print(decode(tokenizer, seq))
    chosen_path = list_of_paths[just_random]


    shape = text.shape[1]
    ids = chosen_path[:, shape:]
    print('CHOSENP', decode(tokenizer, ids))
    return ids
        # chosen_unrepetitive[token] = chosen

    # chosen_token = max(scores, key=scores.get)
    # # chosen_new_token = chosen_unrepetitive[chosen_token]
    # full = torch.cat((chosen_token, chosen_new_token), dim=0)
    # return full

def fluency_as_one(text, n_token_fwd, target_score, scores: dict, n_try, temp, tokenizer):
    #SIGNIFICANTLY SLOWER. PROBABLY DONT USE
    #(1/N) * sum(log P(token_i | context + preceding_tokens))
    optmz = optim.AdamW(model.parameters())
    loss_C = nn.CrossEntropyLoss()

    for token, _ in scores.items():
        # fix under: solved
        # token_tensor = torch.tensor([[token]], dtype=torch.bfloat16)
        candidate_context = torch.cat((text, torch.tensor([[token]])), dim=-1)
        bin = [(candidate_context, 0.0)]
        for _ in range(n_token_fwd):
            next_bin = []
            for context, score in bin:
                # inputs = context[:, :-1]
                # targets = context[:, 1:]
                Loss_Func(context, optmz, loss_C, epochs=2)
                
                lgt_ctx = logits_for_ids(context, model)

                new_tokens, probs = generate(lgt_ctx, n_try, temp, banned=banned_toks)
                highest, id = torch.max(probs, dim=-1)
                confidence_of_that = -torch.log(highest)

                # chosen = torch.multinomial(new_tokens, num_samples=1)
                # f_token = torch.gather(inputs=probs, dim=-1, targets=chosen)
                # fix: no more negative logits (remove log softmax)
        
                # token_log_probs = log_probs[torch.arange(len(new_tokens)), new_tokens]
                for token in new_tokens:
                    token = token.unsqueeze(0).unsqueeze(0)
                    print('toki', token, token.dim())
                    with torch.no_grad():
                        Loss = f.cross_entropy(lgt_ctx.unsqueeze(0).permute(0, 2, 1), token, reduction='mean')
                    candidate_context = torch.cat((context, token), dim=-1)
                    score += float(Loss.item()) - float(confidence_of_that.item())
                    next_bin.append([candidate_context, score])
            print('NEXTBIN', next_bin)
            bin = [min(next_bin, key=lambda v: v[1])]
            print('CB', bin)

    tokens = bin[0][0]
    length = text.shape[1]
    return tokens[:, length:]
        # fluency_scores[token] = [fluency, best_token_id]  

    # best_fluency = max(fluency_scores, key=lambda k: fluency_scores[k][0])
    # fluency, best_chosen = fluency_scores[best_fluency]

    # full_chosen = torch.cat((token, best_chosen), dim=0)
    # return full_chosen



def average_greedy(text: torch.tensor, n_token_forward, target_score, scores: dict, n_try, temp):
    branched_scores = {}
    # chosen = max(scores, key=scores.get)
    # chosen_score = scores[chosen]

    # chosen = torch.tensor([[chosen]])

    for token, right_token in scores.items():
        token = torch.tensor([[token]])
        container = [(torch.cat((text, token), dim=-1), 0.0)]
        for _ in range(n_token_forward):
            new = []
            for context, mean_scores in container:
                averages = {}
                logits = logits_for_ids(context, model)
                new_tokens, probs = generate(logits, n_try, temp, banned=banned_toks)
                for n_token in new_tokens:
                    token_score = scoring(n_token, f.softmax(logits))
                    averages[n_token] = each_scoring(right_token, token_score, target_score, 'subtract')
                mean_score = sum(averages.values()) / len(averages)
                chosen = abs_deviations(mean_score, averages)
                print('lol chosen for the 40th time', chosen)
                plus_score = mean_scores + mean_score
                new_ctx = torch.cat((context, chosen.view(1, 1)), dim=-1)
                new.append([new_ctx, plus_score])
            container = new
            #OBSERVE THIS
            val = container[0][0][0, -1:].item()
            print('val', val)
            val_lgt = logits_for_ids(container[0][0], model)
            print('val lgt', val_lgt)
            right_token = scoring(val, f.softmax(val_lgt))
            print('CS', right_token)
            print('CONTAINER for the AVERAGE GREEDY', container)
        branched_scores[token] = [container[0]]
            
    print(branched_scores)
    chosen_branch, chosen_value = max(branched_scores.items(), key=lambda value: value[1][0][1])
    print(chosen_branch, chosen_value)
    get = branched_scores[chosen_branch][0][0]
    print('get', get)
    length = text.shape[1]
    get = get[:, length:]
    return get
    # best_mean = max(branched_scores, key=lambda k: branched_scores[k][0])
    # mean, chosen_tok = branched_scores[best_mean]

    # full = torch.cat((token, chosen_tok))
    # return full

# def n_token_forward(n_tokens_forward, method, text: torch.tensor, n_try, temp, scores: dict, p=0.9, target_score=None):
#     # method must == strings in auto_input
#     auto_input = {
#         'greedy': lambda: greedy_ahead(text, target_score, scores, n_try, temp),
#         'non_repetitive': lambda: non_repetitive(text, scores, n_try, temp, p),
#         'fluency': lambda: fluency_as_one(text, scores, n_try, temp, tokenizer),
#         'average_max': lambda: average_max_calculation(text, target_score, scores, n_try, temp)
#     }
#     chosen_method = auto_input.get(method)
#     if chosen_method is None:
#         raise ValueError('Methods: greedy, non_repititive, fluency, average_max')

    # What is the prediction for 2028 presidential election. I [cannot provide a definitive] [...] [...]

def candidates(tokenizer, text: str, method: str, max_n_tokens, n_tokens_fw, n_try, temp=1.0, p=None):
    global nlp
    # n_token_forward for now should just be between 2 <= n <= 4
    if n_tokens_fw not in range(2, 5):
        print(f'n_token_forward: {n_tokens_fw}')
        raise ValueError("4 >= n_token_forward >= 2")

    # ----------------------------------------------------------------------------------------------------------

    tokenized_prompt, embeds, logits = tokenize(text, tokenizer, model)
    # scored prompt
    prompt_ids, probs = probs_for_prompt(tokenized_prompt)
    print('p ids', prompt_ids)
    print(probs.shape, probs.ndim)
    # FIX: WHY WE USING MEAN OF IDS? JUST USE LAST PROMPT TOKEN OR SOMETHING
    prompt_score = scoring(torch.tensor(prompt_ids), probs)
    print('haha2', prompt_score)
    #FIX: solved

    # if chosen_method is None:
    #     raise ValueError('Methods: greedy, non_repititive, fluency, average_max')

    # if chosen_method == 'non_reptitive' and p is None:
    #     raise ValueError('need p for Nucleus Sampling')
    
    # print(tokenized_prompt.ndim)
    # print(tokenized_prompt)
    # 2dims

    # method must == strings in auto_input 
    append_this = []
    append_this_2d = torch.tensor(append_this).unsqueeze(0)
    print(append_this_2d)
    #fix:
    if append_this_2d.numel() == 0:
        so_far_gen = tokenized_prompt
    else:
        so_far_gen = torch.cat((tokenized_prompt, append_this_2d), dim=-1)
    print('sfg', decode(tokenizer, so_far_gen))
    print('sfg shape:', so_far_gen.shape)

    #generate CANDIDATES
    # predict_this = logits_for_ids(so_far_gen, model)
    # tokens_to_try, _, logits = generate(predict_this, n_try, temp)

    # print('token', tokens_to_try.squeeze(0).tolist())
    # list_of_ids = tokens_to_try.squeeze(0).tolist()

    # print(decode(tokenizer, tokens_to_try.tolist()))
    # -----------------------------------------------------------------------------------------------------------------
    count = 0

    if not isinstance(append_this, list):
        append_this = append_this.tolist()

    for _ in range(max_n_tokens):
        hit_eot = False
        scores = {}
        predict_this = logits_for_ids(so_far_gen, model)
        print('pt', predict_this.shape)
        tokens_to_try, _ = generate(predict_this, n_try, temp, banned=banned_toks)
        print('t^3', decode(tokenizer, tokens_to_try))
        print('token', tokens_to_try.squeeze(0).tolist())
        list_of_ids = tokens_to_try.squeeze(0).tolist()

        for token in list_of_ids:
            if token == end_of_turn:
                hit_eot = True
            d_token = decode(tokenizer, token)
            print(d_token)


            print('tagging', d_token, pos_tagging(d_token))
            token_to_tensor = torch.tensor([[token]], device=model.device)
            full_ids = torch.cat((so_far_gen, token_to_tensor), dim=-1)
            logits = logits_for_ids(full_ids, model)
            probs = f.softmax(logits, dim=-1)
            token_score = scoring(token, probs)
            print('ts score', token_score)

            if pos_tagging(d_token) >= 0.3:
                print('confirmed enter', d_token)
                # probs = f.softmax(logits, dim=-1)
                # score = scoring(token, probs)
                scores[token] = token_score
                activate = True

                # print('concat', decode(tokenizer, concat), type(concat))

                # append_this.append(concat)

                # so_far_gen = torch.cat((so_far_gen, torch.tensor(concat)), dim=-1)

            # implement for <= 0.3 to be auto put no need to generate more use that as next token generation
            else:
                if token_score >= 0.70:
                    append_this.append(token)
                    print(so_far_gen, token_to_tensor, token_to_tensor.dim(), so_far_gen.dim())
                    so_far_gen = torch.cat((so_far_gen, token_to_tensor), dim=-1)
                    activate = False
                    break

                else: 
                    scores[token] = float('-inf')
                    activate = True
                    continue


        if hit_eot:
                break

        elif activate:
            if method == 'greedy': 
                concat = greedy_ahead(so_far_gen, n_tokens_fw, prompt_score, scores, n_try, temp)
                print(concat)
            elif method == 'non_repetitive': 
                concat = non_repetitive(so_far_gen, n_tokens_fw, scores, n_try, temp, p)
            elif method == 'fluency': 
                concat = fluency_as_one(so_far_gen, n_tokens_fw, prompt_score, scores, n_try, temp, tokenizer)
            elif method == 'average_greedy': 
                concat = average_greedy(so_far_gen, n_tokens_fw, prompt_score, scores, n_try, temp)
            else:
                raise ValueError('methods: greedy, average_greedy, non_repetitive, fluency')

            print("hey im concat:", concat)

            if not isinstance(concat, torch.Tensor):
                concat = torch.tensor(concat)

                if concat.ndim != so_far_gen.ndim:
                    concat.unsqueeze(0)

            append_this.append(concat)

            so_far_gen = torch.cat((so_far_gen, concat), dim=-1)
            print('new_sfg:', decode(tokenizer, so_far_gen))

        else:
            raise(NameError("Activate and eot"))
    
        count += 1
        print(count)
            
    print('marked', append_this)
    print(type(append_this))
    full = []
    for i in range(len(append_this)):
        full.append(decode(tokenizer, append_this[i]))
    print(full)
    return 

# [0.00, 0.00, 0.45]


                
# inputs = tokenizer(text, return_tensors='pt', return_offsets_mapping=True)
# for tok_id, (start, end) in zip(inputs['input_ids'][0], inputs['offset_mapping'][0]):
#     print(tokenizer.decode([tok_id]), (start.item(), end.item()))
text = "What is the prediction for 2028 presidential election."
messages = [{'role': 'system', 'content': 'You are a helpful assistant. Reply in plain text with no HTML tags, headers, or special text formattings. If you need to use a blockquote, replace it with bullet points.'}, {'role': 'user', "content": text}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)

print('tokens', tokenizer(text)['input_ids'])
print('decoding:', tokenizer.decode(tokenizer(text)['input_ids']))
# _, raw = tokenize(text, tokenizer, model)
# c, i = topk_prob(raw, 40, 0.7)
# print(decode(tokenizer, i))
print('tags:', pos_tagging(text))

# tokens_to_try, embed, logits = generate(text, 3, 1.0)

# print(tokens_to_try)
#add isinstance
#add .to(model_device)

# print('candidates:', candidates(tokenizer, prompt, method='fluency', max_n_tokens=30, n_tokens_fw=3, n_try=3, temp=1.0))
# this seems to be best parameters for tokenizer, prompt, 'non_repetitive', 30, 3, 3, temp=0.90, p=0.95) rep_penalty was set at 1.05
print('candidates:', candidates(tokenizer, prompt, method='greedy', max_n_tokens=100, n_tokens_fw=3, n_try=3, temp=1.0))