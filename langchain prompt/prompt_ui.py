from langchain_ollama import ChatOllama
import streamlit as st
import warnings
warnings.filterwarnings("ignore", module="transformers")
from langchain_core.prompts import PromptTemplate, load_prompt


# Initialize model
llm = ChatOllama(model="llama3.2")

st.header("Ollama Chat Model with Streamlit Research Tool")

paper_input = st.selectbox(
    "Select Research Paper Name",
    [
        "Select...",
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis"
    ]
)

style_input = st.selectbox(
    "Select Explanation Style",
    [
        "Beginner-Friendly",
        "Technical",
        "Code-Oriented",
        "Mathematical"
    ]
)

length_input = st.selectbox(
    "Select Explanation Length",
    [
        "Short (1-2 paragraphs)",
        "Medium (3-5 paragraphs)",
        "Long (detailed explanation)"
    ]
)

template = load_prompt("template.json")

# ✅ Chain: prompt | llm
chain = template | llm

if st.button("Summarize"):
    if paper_input != "Select...":
        try:
            result = chain.invoke({
                "paper_input": paper_input,
                "style_input": style_input,
                "length_input": length_input
            })
            st.write(result.content)
        except Exception as e:
            st.error(f"Error: {e}")
    else:
        st.warning("Please select a research paper!")