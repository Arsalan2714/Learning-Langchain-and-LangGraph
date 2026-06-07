import os
import re
from dotenv import load_dotenv
import streamlit as st

from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage



load_dotenv()

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="YT ChatBot",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# Custom CSS — dark cinematic theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;800&family=DM+Mono:wght@400;500&display=swap');

  html, body, [class*="css"] {
    font-family: 'DM Mono', monospace;
    background-color: #0d0d0d;
    color: #e8e8e0;
  }

  .stApp { background-color: #0d0d0d; }

  h1, h2, h3 {
    font-family: 'Syne', sans-serif;
    letter-spacing: -0.03em;
  }

  .app-header {
    text-align: center;
    padding: 2rem 0 1.2rem 0;
    border-bottom: 1px solid #2a2a2a;
    margin-bottom: 1.5rem;
  }
  .app-header h1 {
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #ff4e4e, #ff9a3c);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
  }
  .app-header p {
    color: #666;
    font-size: 0.85rem;
    margin-top: 0.3rem;
  }

  .stTextInput > div > div > input {
    background: #161616 !important;
    border: 1px solid #333 !important;
    border-radius: 8px !important;
    color: #e8e8e0 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.9rem !important;
    padding: 0.6rem 1rem !important;
  }
  .stTextInput > div > div > input:focus {
    border-color: #ff4e4e !important;
    box-shadow: 0 0 0 2px rgba(255,78,78,0.15) !important;
  }

  .stButton > button {
    background: linear-gradient(135deg, #ff4e4e, #ff9a3c) !important;
    color: #0d0d0d !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.5rem 1.4rem !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.04em !important;
    transition: opacity 0.2s !important;
  }
  .stButton > button:hover { opacity: 0.85 !important; }

  .chat-bubble {
    padding: 0.75rem 1rem;
    border-radius: 10px;
    margin: 0.4rem 0;
    font-size: 0.88rem;
    line-height: 1.6;
    max-width: 90%;
  }
  .user-bubble {
    background: #1e1e1e;
    border: 1px solid #2e2e2e;
    margin-left: auto;
    text-align: right;
  }
  .bot-bubble {
    background: #181818;
    border-left: 3px solid #ff4e4e;
  }

  .panel-card {
    background: #111;
    border: 1px solid #222;
    border-radius: 12px;
    padding: 1.2rem;
    height: 100%;
  }
  .panel-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    color: #555;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
  }

  .status-badge {
    display: inline-block;
    padding: 0.2rem 0.7rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-bottom: 0.5rem;
  }
  .badge-ready   { background: #1a3a1a; color: #4caf50; border: 1px solid #2d5a2d; }
  .badge-idle    { background: #2a2a2a; color: #888;    border: 1px solid #333; }
  .badge-loading { background: #3a2a0a; color: #ff9a3c; border: 1px solid #5a3a0a; }

  .lang-badge {
    display: inline-block;
    padding: 0.15rem 0.6rem;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 500;
    margin-bottom: 0.8rem;
    background: #1a1a2e;
    color: #7eb8f7;
    border: 1px solid #2a2a4e;
  }

  .chat-scroll {
    max-height: 420px;
    overflow-y: auto;
    padding-right: 4px;
  }

  .transcript-box {
    background: #0d0d0d;
    border: 1px solid #1e1e1e;
    border-radius: 8px;
    padding: 0.8rem;
    max-height: 200px;
    overflow-y: auto;
    font-size: 0.78rem;
    color: #666;
    line-height: 1.7;
  }

  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 0 !important; }
  hr { border-color: #1e1e1e !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def extract_video_id(url: str):
    patterns = [
        r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})",
        r"(?:embed/)([A-Za-z0-9_-]{11})",
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None


@st.cache_resource(show_spinner=False)
def fetch_transcript(video_id: str):
    """
    Fetch transcript using youtube-transcript-api v1.x (instance-based API).
    Priority:
      1. Manual English captions
      2. Auto-generated English captions
      3. Any non-English → translate to English via YouTube's API

    Returns: (transcript: list[dict], lang_note: str)
    Raises: RuntimeError with a clear message on failure.
    """

    def parse_raw(raw):
        # v1.x returns FetchedTranscript; each item has .text and .start attributes
        result = []
        for e in raw:
            try:
                text = (e.get("text", "") if isinstance(e, dict) else e.text).strip()
                start = e.get("start", 0) if isinstance(e, dict) else e.start
                if text:
                    result.append({"text": text, "start": start})
            except Exception:
                pass
        return result

    # v1.x: instantiate the API first
    ytt = YouTubeTranscriptApi()

    # List all available transcripts
    try:
        tlist = ytt.list(video_id)
    except TranscriptsDisabled:
        raise RuntimeError("Transcripts are disabled for this video by the uploader.")
    except NoTranscriptFound:
        raise RuntimeError("No transcripts found for this video.")
    except Exception as e:
        raise RuntimeError(f"Could not fetch transcript list: {e}")

    # 1. Manual English
    try:
        t = tlist.find_manually_created_transcript(["en", "en-US", "en-GB"])
        return parse_raw(t.fetch()), "🇬🇧 English (manual captions)"
    except Exception:
        pass

    # 2. Auto-generated English
    try:
        t = tlist.find_generated_transcript(["en", "en-US", "en-GB"])
        return parse_raw(t.fetch()), "🇬🇧 English (auto-generated captions)"
    except Exception:
        pass

    # 3. Any other language → translate to English
    last_error = None
    for t in tlist:
        original_lang = t.language
        original_code = t.language_code
        try:
            translated = t.translate("en")
            raw = translated.fetch()
            return (
                parse_raw(raw),
                f"🌐 Translated to English from {original_lang} ({original_code})"
            )
        except Exception as e:
            last_error = e
            # Translation not supported; fetch original as-is
            try:
                raw = t.fetch()
                return (
                    parse_raw(raw),
                    f"⚠️ Fetched as-is in {original_lang} ({original_code}) — translation unavailable"
                )
            except Exception:
                continue

    raise RuntimeError(
        f"Could not fetch or translate any transcript for this video. "
        f"Last error: {last_error}"
    )


@st.cache_resource(show_spinner=False)
def build_chain(video_id: str, hf_token: str):
    transcript_data, lang_note = fetch_transcript(video_id)
    full_text = " ".join(c["text"] for c in transcript_data)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([full_text])

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embeddings)
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    llm = HuggingFaceEndpoint(
        repo_id="meta-llama/Llama-3.1-8B-Instruct",
        task="conversational",
        huggingfacehub_api_token=hf_token,
        temperature=0.2,
    )
    chat_model = ChatHuggingFace(llm=llm)

    prompt = PromptTemplate(
        template="""You are a helpful assistant that answers questions based only on the provided YouTube video transcript.
If the context doesn't contain the answer, say "I couldn't find that in the video."

Context:
{context}

Question: {question}

Answer:""",
        input_variables=["context", "question"],
    )

    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)

    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    })

    chain = (
        parallel_chain
        | prompt
        | RunnableLambda(lambda x: [HumanMessage(content=x.to_string())])
        | chat_model
        | StrOutputParser()
    )
    return chain, transcript_data, lang_note


# ─────────────────────────────────────────────
# Session State Init
# ─────────────────────────────────────────────
for key, default in {
    "messages": [],
    "chain": None,
    "transcript": [],
    "lang_note": "",
    "video_id": None,
    "status": "idle",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <h1>🎬 YT ChatBot</h1>
  <p>Paste a YouTube link · Ask anything about the video</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    hf_token = st.text_input(
        "HuggingFace API Token",
        type="password",
        placeholder="hf_...",
        value=os.environ.get("HUGGINGFACEHUB_API_TOKEN", ""),
    )
    st.caption("Get your free token at [huggingface.co](https://huggingface.co/settings/tokens)")
    st.divider()
    st.markdown("**Model:** Llama-3.1-8B-Instruct")
    st.markdown("**Embeddings:** all-MiniLM-L6-v2")
    st.markdown("**Vector DB:** FAISS")
    st.divider()
    st.markdown("**🌐 Language Support**")
    st.caption("Transcripts are auto-translated to English if the video is in another language.")


# ─────────────────────────────────────────────
# URL Input Row
# ─────────────────────────────────────────────
url_col, btn_col = st.columns([5, 1])
with url_col:
    yt_url = st.text_input(
        label="YouTube URL",
        placeholder="https://www.youtube.com/watch?v=...",
        label_visibility="collapsed",
    )
with btn_col:
    load_btn = st.button("Load Video", use_container_width=True)


# ─────────────────────────────────────────────
# Load Video Logic
# ─────────────────────────────────────────────
if load_btn:
    if not hf_token:
        st.error("⚠️  Please enter your HuggingFace API token in the sidebar.")
    elif not yt_url.strip():
        st.warning("Please paste a YouTube URL above.")
    else:
        vid_id = extract_video_id(yt_url)
        if not vid_id:
            st.error("❌ Couldn't parse a valid YouTube video ID from that URL.")
        else:
            st.session_state.status = "loading"
            st.session_state.messages = []
            with st.spinner("Fetching transcript & building vector store…"):
                try:
                    chain, transcript_data, lang_note = build_chain(vid_id, hf_token)
                    st.session_state.chain = chain
                    st.session_state.transcript = transcript_data
                    st.session_state.lang_note = lang_note
                    st.session_state.video_id = vid_id
                    st.session_state.status = "ready"
                    st.success(f"✅ Video loaded! ({lang_note})")
                except Exception as e:
                    st.session_state.status = "idle"
                    st.error(f"Failed to load video: {e}")


# ─────────────────────────────────────────────
# Dashboard — two columns
# ─────────────────────────────────────────────
left_col, right_col = st.columns([1, 1], gap="medium")

# ── LEFT: Video Preview + Transcript ──────────
with left_col:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-label">📺 Video Preview</div>', unsafe_allow_html=True)

    if st.session_state.video_id:
        st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}")

        if st.session_state.lang_note:
            st.markdown(
                f'<span class="lang-badge">{st.session_state.lang_note}</span>',
                unsafe_allow_html=True,
            )

        if st.session_state.transcript:
            st.markdown('<div class="panel-label" style="margin-top:0.5rem;">📝 Transcript Preview</div>', unsafe_allow_html=True)
            preview_text = " ".join(c["text"] for c in st.session_state.transcript[:60])
            st.markdown(
                f'<div class="transcript-box">{preview_text}…</div>',
                unsafe_allow_html=True,
            )
            st.caption(f"Total segments: {len(st.session_state.transcript)}")
    else:
        st.markdown(
            """<div style="height:220px;display:flex;align-items:center;
            justify-content:center;color:#333;font-size:0.85rem;
            border:1px dashed #222;border-radius:8px;">
            No video loaded yet
            </div>""",
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


# ── RIGHT: Chat Interface ──────────────────────
with right_col:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-label">💬 Chat</div>', unsafe_allow_html=True)

    status = st.session_state.status
    badge_class = {"idle": "badge-idle", "loading": "badge-loading", "ready": "badge-ready"}.get(status, "badge-idle")
    badge_text  = {"idle": "⬤  Idle — load a video first", "loading": "⬤  Loading…", "ready": "⬤  Ready"}.get(status, "")
    st.markdown(f'<span class="status-badge {badge_class}">{badge_text}</span>', unsafe_allow_html=True)

    st.markdown('<div class="chat-scroll">', unsafe_allow_html=True)
    if not st.session_state.messages:
        st.markdown(
            '<p style="color:#333;font-size:0.82rem;padding:1rem 0;">Ask something like:<br>'
            '"Summarize this video"<br>"What topics are covered?"<br>"Explain the main idea"</p>',
            unsafe_allow_html=True,
        )
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="chat-bubble user-bubble">🧑 {msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="chat-bubble bot-bubble">🤖 {msg["content"]}</div>',
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    q_col, s_col = st.columns([5, 1])
    with q_col:
        user_input = st.text_input(
            "Ask a question",
            placeholder="What is this video about?",
            label_visibility="collapsed",
            key="chat_input",
            disabled=(st.session_state.status != "ready"),
        )
    with s_col:
        send_btn = st.button("Send", use_container_width=True, disabled=(st.session_state.status != "ready"))

    if send_btn and user_input.strip():
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.spinner("Thinking…"):
            try:
                answer = st.session_state.chain.invoke(user_input)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"⚠️ Error: {e}",
                })
        st.rerun()

    if st.session_state.messages:
        if st.button("🗑 Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)