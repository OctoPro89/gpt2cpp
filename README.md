# gpt2cpp
A custom locally run AI, based on OpenAI's chatgpt (specifically GPT2 and its weights) and llm.c.

# Building
All that's required is a decent chunk of RAM and a beefy processor based on what model you want to run.  
First clone the repo, then run  

```console
pip install torch transformers numpy
python scripts/export_gpt2.py --model gpt2 --out-dir models
```  
  
This wil set up the basic GPT2 124M (about 500 MB filesize) as well as the tokenizer.  
**IMPORTANT** These are from OpenAI's official site, I do not claim ownership for these resources.  

# Running
Once this is done, build the project with Visual Studio, then run  

```console
gpt2.exe chat --model models\gpt2_124M.bin --tokenizer models\gpt2_tokenizer.bin
```

And you're set!

# Running GPT2-XL
To run OpenAI's biggest weights for the GPT2 architecture, begin by downloading the weights:  

```console
python scripts/export_gpt2.py --model gpt2-xl --out-dir models
```

**IMPORTANT** The filesize for this is about **6.5 Gigabytes** and is quite large. Running this model also requires AT LEAST ~7.5 GB of RAM
Then run this to test it:  

```console
gpt2.exe chat --model models\gpt2_xl.bin --tokenizer models\gpt2_tokenizer.bin
```

This is equivalent to about what was possible in around November 2019 ChatGPT.