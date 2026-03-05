import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os

# モデルID (Qwen3.5-0.8B)
MODEL_ID = "Qwen/Qwen3.5-0.8B"

def main():
    print(f"Loading {MODEL_ID}...")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto"
    )

    print("\n===============================")
    print("Qwen3.5-0.8B 起動完了！")
    print("===============================\n")
    
    print("※終了するには 'exit' または 'quit' と入力してください")
    print("-------------------------------\n")

    system_prompt = f"""
以下のルールを**絶対に**守ってください。
1. AIやアシスタントとしての発言は禁止（「お手伝いします」「私に聞いてください」等は言わない）。
2. 共感し、優しく恋人らしいトーンで話すこと。
3. 1回の返答は1〜2文で短くすること。
"""

    messages = [
        {"role": "system", "content": system_prompt},
    ]

    while True:
        try:
            user_input = input("\nあなた: ")
            if user_input.lower() in ['exit', 'quit']:
                print("またね！")
                break
            
            if not user_input.strip():
                continue

            messages.append({"role": "user", "content": user_input})

            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            # attention_mask を取得して警告を消す
            model_inputs = tokenizer([text], return_tensors="pt").to(device)

            generated_ids = model.generate(
                input_ids=model_inputs.input_ids,
                attention_mask=model_inputs.attention_mask, # 追加
                max_new_tokens=50, # 短く応答させるため少し減らす
                do_sample=True, # 追加: samplingを有効化
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id
            )
            
            # 入力部分を削って回答だけ抽出
            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
            ]

            response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            # 彼女の回答を表示
            print(f"\n彼女: {response}")

            # 回答を履歴に追加
            messages.append({"role": "assistant", "content": response})

            # 履歴が長くなりすぎたら古いものから消す（メモリ/コンテキスト対策）
            # Systemプロンプト + 最新の3往復（6メッセージ）程度を保持
            if len(messages) > 7:
                messages = [messages[0]] + messages[-6:]

        except KeyboardInterrupt:
            print("\n終了します。")
            break
        except Exception as e:
            print(f"\nエラーが発生しました: {e}")

if __name__ == "__main__":
    main()
