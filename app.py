import validators
import streamlit as st
import re
from urllib.parse import urlparse, parse_qs

from langchain.prompts import PromptTemplate
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from langchain_huggingface import HuggingFaceEndpoint


## --------- FUNCTION TO CLEAN YOUTUBE URL ---------
def clean_youtube_url(url):
    parsed_url = urlparse(url)

    # Normal YouTube URL
    if "youtube.com" in url:
        query = parse_qs(parsed_url.query)
        if "v" in query:
            return f"https://www.youtube.com/watch?v={query['v'][0]}"

    # Short URL (youtu.be)
    if "youtu.be" in url:
        video_id = parsed_url.path.strip("/")
        return f"https://www.youtube.com/watch?v={video_id}"

    return url


## --------- STREAMLIT APP ---------
st.set_page_config(page_title="LangChain: Summarize Text From YT or Website", page_icon="🦜")
st.title("🦜 LangChain: Summarize Text From YT or Website")
st.subheader('Summarize URL')


## Sidebar for API Key
with st.sidebar:
    hf_api_key = st.text_input("Huggingface API Token", value="", type="password")

generic_url = st.text_input("URL", label_visibility="collapsed")


## LLM (Fixed parameters)
repo_id = "mistralai/Mistral-7B-Instruct-v0.3"
llm = HuggingFaceEndpoint(
    repo_id=repo_id,
    max_new_tokens=300,
    temperature=0.7,
    huggingfacehub_api_token=hf_api_key
)


## Prompt
prompt_template = """
Provide a summary of the following content in 300 words:
Content:{text}
"""
prompt = PromptTemplate(template=prompt_template, input_variables=["text"])


## --------- MAIN BUTTON ---------
if st.button("Summarize the Content from YT or Website"):

    if not hf_api_key.strip() or not generic_url.strip():
        st.error("Please provide the information to get started")

    elif not validators.url(generic_url):
        st.error("Please enter a valid Url. It can may be a YT video utl or website url")

    else:
        try:
            with st.spinner("Waiting..."):

                ## --------- LOADER LOGIC ---------
                            docs = []

            if "youtube.com" in generic_url or "youtu.be" in generic_url:
                clean_url = clean_youtube_url(generic_url)

                try:
                    loader = YoutubeLoader.from_youtube_url(
                        clean_url,
                        add_video_info=True,
                        language=["en"]
                    )
                    docs = loader.load()

                except Exception as yt_error:
                    st.warning("⚠️ This video does not have accessible transcripts.")
                    st.stop()

            else:
                loader = UnstructuredURLLoader(
                    urls=[generic_url],
                    ssl_verify=False,
                    headers={"User-Agent": "Mozilla/5.0"}
                )
                docs = loader.load()

                ## --------- SUMMARIZATION ---------
                chain = load_summarize_chain(
                    llm,
                    chain_type="stuff",
                    prompt=prompt
                )

                output_summary = chain.invoke(docs)

                st.success(output_summary)

        except Exception as e:
            st.error(f"Error: {str(e)}")