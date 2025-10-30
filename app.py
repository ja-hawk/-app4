# app.py (Streamlit版)
import io  # これを一番上に追加！
import streamlit as st
from diffusers import StableDiffusionPipeline
import torch
from PIL import Image
import re

st.set_page_config(page_title="ドットツイート", layout="wide")

# モデル（軽量版）
@st.cache_resource
def load_model():
    model_id = "runwayml/stable-diffusion-v1-5"
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, torch_dtype=torch.float16
    )
    pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")
    return pipe

pipe = load_model()

def extract_keyword(text):
    text = re.sub(r"[！!?.。、\n]", " ", text)
    words = text.split()
    priority = ["猫", "犬", "ロボット", "剣", "城", "宇宙", "魔法", "ラーメン", "ゲーム", "アニメ"]
    for word in words:
        if word in priority:
            return word
    return words[0] if words else "pixel art"

st.title("🎮 ドットツイート生成機")
st.markdown("ツイート文 → **1秒で16pxドット絵**！")

# 入力
col1, col2 = st.columns([3, 1])
with col1:
    tweet_text = st.text_area("ツイート内容を入力", 
                             placeholder="例: 今日のランチはラーメン！",
                             height=100)
with col2:
    if st.button("🎨 生成！", type="primary"):
        if tweet_text:
            with st.spinner("ドット絵生成中..."):
                keyword = extract_keyword(tweet_text)
                prompt = f"16x16 pixel art {keyword}, 8-bit, retro game style"
                
                image = pipe(prompt, 
                           width=512, height=512,
                           num_inference_steps=20,
                           guidance_scale=7.5).images[0]
                
                # 16pxドット絵化
                dot_art = image.resize((16, 16), Image.NEAREST)
                dot_art = dot_art.convert("P", palette=Image.ADAPTIVE, colors=8)
                dot_art = dot_art.convert("RGB").resize((256, 256), Image.NEAREST)
                
                st.image(dot_art, caption=f"🔥 {keyword} ドット絵", use_column_width=True)
                
                # ダウンロードボタン
                buf = io.BytesIO()
                dot_art.save(buf, format="PNG")
                st.download_button(
                    "💾 PNG保存",
                    buf.getvalue(),
                    f"dot_{keyword}.png",
                    "image/png"
                )
        else:
            st.warning("ツイート文を入力してね！")

# 例
st.markdown("### 💡 例")
examples = ["猫がかわいい", "ラーメン食べた", "宇宙旅行", "ゲームクリア！"]
for ex in examples:
    if st.button(ex, key=ex):
        st.text_area("ツイート内容を入力", ex, height=100, key="example")
