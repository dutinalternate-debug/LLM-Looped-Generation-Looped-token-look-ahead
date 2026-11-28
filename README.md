# LLM-Looped-Generation-Looped-token-look-ahead
### In torch and jax. 
[Torch](https://github.com/dutinalternate-debug/LLM-Looped-Generation-Looped-token-look-ahead/blob/main/yeah.py)

[Jax](https://github.com/dutinalternate-debug/LLM-Looped-Generation-Looped-token-look-ahead/blob/main/don't.py)
---
Jax is slightly slower but depends on prompt. 

Slow in general as no kv cache and multiple look aheads can happen in a time. 

Still error bound. 
---
**N_token_foward = Number of generations**

**Using Gemma 4 Effective 2 Billion**
