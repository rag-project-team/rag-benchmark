"""
Amazon TR/EN RAG cevaplarını başka bir dil modeliyle (LLM) yeniden üretir.

Amaç: cevabı yazan model değişince Türkçe ve İngilizce sonuçlar nasıl değişiyor?
Her şey src/amazon_tr_vs_en/rag_answers.py ile aynıdır (e5-small, istem
rag_tren_v1, top_k=3, temperature 0, 240 parçalık indeks); yalnızca LLM değişir.
Kod kopyalanmaz: o script olduğu gibi yüklenir, sadece model adı ve çıktı
klasörü değiştirilir.

Sonda getirilen parçaların qwen3 çalıştırmasıyla aynı olduğu kontrol edilir
(aynı değilse karşılaştırma yalnızca LLM farkını ölçmez).

İki tür model vardır: bilgisayarda Ollama ile çalışanlar ve EVREN API'sinden
çağrılanlar. EVREN'de yalnızca ollama.chat çağrısının yerine API çağrısı konur;
istem, temperature 0 ve 256 token sınırı aynıdır, düşünme modu kapatılır.
EVREN anahtarı EVREN_API_KEY ortam değişkeninden okunur, dosyaya yazılmaz.
EVREN süreleri ağ gecikmesini de içerir, yerel sürelerle karşılaştırılmaz.

Kullanım (proje klasöründen):
    python src/llm_comparison/rag_answers_amazon.py                              # Ollama açıkken
    python src/llm_comparison/rag_answers_amazon.py --model deepseek-v4.1-flash  # EVREN
Çıktı:
    results/llm_comparison/rag_answers_<model>/rag_answers_en.csv
    results/llm_comparison/rag_answers_<model>/rag_answers_tr.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

# kısa ad -> (Ollama adı, `ollama list` çıktısındaki ID)
MODELS = {
    "tiny-aya-global": ("hf.co/CohereLabs/tiny-aya-global-GGUF:Q4_K_M", "33e2ef2c3145"),
}
# EVREN'den çağrılan modeller (kısa ad = API'deki ad)
EVREN_MODELS = ["deepseek-v4.1-flash"]
EVREN_URL = "https://evren-llmapi.ssyz.org.tr/v1"
MAX_RETRIES = 4


class ChatResult(dict):
    """ollama.chat cevabı gibi okunur: r["message"]["content"], r.done_reason."""
    done_reason = None


def evren_chat_client():
    """rag_answers.py'nin kullandığı ollama.chat'in EVREN karşılığı."""
    from openai import OpenAI

    api_key = os.environ.get("EVREN_API_KEY")
    if not api_key:
        raise SystemExit("EVREN_API_KEY ortam değişkeni tanımlı değil")
    client = OpenAI(api_key=api_key, base_url=EVREN_URL, timeout=120)

    def chat(model, messages, options):
        for attempt in range(1, MAX_RETRIES + 1):
            start = time.perf_counter()
            try:
                r = client.chat.completions.create(
                    model=model, messages=messages,
                    temperature=options["temperature"],
                    max_tokens=options["num_predict"],
                    extra_body={"chat_template_kwargs": {"thinking": False,
                                                         "enable_thinking": False}},
                )
                break
            except Exception as e:
                if attempt == MAX_RETRIES:
                    raise
                print(f"  hata ({type(e).__name__}), {15 * attempt} sn sonra tekrar denenecek")
                time.sleep(15 * attempt)

        msg = r.choices[0].message.model_dump()
        if msg.get("reasoning") or msg.get("reasoning_content"):
            raise SystemExit("Düşünme modu kapanmamış, çalıştırma durduruldu.")
        if r.model != model:
            raise SystemExit(f"İstenen model {model}, cevap veren model {r.model}")
        out = ChatResult(
            message={"content": msg.get("content") or ""},
            load_duration=0,
            total_duration=(time.perf_counter() - start) * 1e9,
            prompt_eval_count=r.usage.prompt_tokens,
            eval_count=r.usage.completion_tokens,
        )
        out.done_reason = r.choices[0].finish_reason
        return out

    return SimpleNamespace(chat=chat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=[*MODELS, *EVREN_MODELS], default="tiny-aya-global")
    args = ap.parse_args()
    on_evren = args.model in EVREN_MODELS
    if on_evren:
        evren = evren_chat_client()
        model_name, model_id = args.model, f"EVREN, {date.today()}, thinking off"
    else:
        model_name, model_id = MODELS[args.model]

    # 1) Amazon cevap script'ini olduğu gibi yükle
    path = SRC / "amazon_tr_vs_en" / "rag_answers.py"
    spec = importlib.util.spec_from_file_location("amazon_rag_answers", path)
    amazon = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(amazon)

    # 2) Yalnızca LLM'i ve çıktı klasörünü değiştir
    if on_evren:
        amazon.ollama = evren
    amazon.base.MODEL = model_name
    amazon.base.MODEL_ID = model_id
    out_dir = ROOT / "results" / "llm_comparison" / f"rag_answers_{args.model}"
    amazon.OUT_DIR = out_dir

    print(f"LLM: {model_name} ({model_id})")
    print(f"Çıktı klasörü: {out_dir.relative_to(ROOT)}")
    for lang in amazon.LANGS:
        amazon.run(lang)

    # 3) Kontrol ve kısa özet (qwen3:4b-instruct çalıştırmasıyla)
    print("\nKontrol:")
    for lang in amazon.LANGS:
        old = pd.read_csv(ROOT / "results" / "amazon_tr_vs_en" / f"rag_answers_{lang}.csv")
        new = pd.read_csv(out_dir / f"rag_answers_{lang}.csv")
        m = old.merge(new, on="id", suffixes=("_old", "_new"))
        diff = m[m["retrieved_chunks_old"] != m["retrieved_chunks_new"]]["id"].tolist()
        print(f"  [{lang}] {len(m)} soru, parçalar aynı: {'evet' if not diff else 'HAYIR ' + str(diff)}")
        print(f"  [{lang}] token sınırına takılan cevap: {(new['done_reason'] == 'length').sum()}, "
              f"boş cevap: {new['answer_rag'].fillna('').str.strip().eq('').sum()}")
        print(f"  [{lang}] ortalama istem token: qwen3 {old['prompt_tokens'].mean():.0f}, "
              f"{args.model} {new['prompt_tokens'].mean():.0f} | ortalama üretim: "
              f"qwen3 {old['generation_ms'].mean() / 1000:.2f} sn, "
              f"{args.model} {new['generation_ms'].mean() / 1000:.2f} sn")


if __name__ == "__main__":
    main()