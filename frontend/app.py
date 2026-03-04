import streamlit as st
import requests
import os

# --- Configuration & Page Settings ---
BACKEND_URL = os.getenv("BACKEND_URL", "http://app_backend:8001")

st.set_page_config(
    page_title="NASA Cosmic Discovery", 
    layout="wide", 
    page_icon="🔭"
)

# --- Header Section ---
st.title("NASA Cosmic Discovery Engine")

# Description for users, emphasizing image-based discovery
st.markdown("""
Explore the vast NASA image archives using next-generation AI. This system understands both the **visual patterns** and the **scientific context** of deep space photography.

**What can you do here?**
* **Scientific Retrieval**: Locate specific cosmic events in the archives by their scientific nature (e.g., *"Supernova remnants"* or *"Galaxy collisions"* or *"Eagle Nebula"*).
* **Visual Search**: Find images by describing appearance (e.g., *"A purple spiral galaxy"* or *"eye of god"* or *"Mercury in the deep space"*).
* **AI-Powered Summaries**: Turn on **'AI RAG Enhancement'** to let the AI analyze the retrieved imagery and explain what you are looking at based on NASA records.
""")

st.divider()

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Search Settings")
    
    # Precise mode descriptions for the user
    mode_options = {
        "Scientific Context (BERT)": "Finds images based on their official NASA scientific descriptions.",
        "Visual Features (CLIP)": "Finds images based on visual similarities like color, shape, and structure."
    }
    
    base_mode_label = st.radio(
        "Search Focus", 
        list(mode_options.keys()),
        help="Scientific Context looks at the 'story' behind the image; Visual Features looks at the image itself."
    )
    st.caption(mode_options[base_mode_label])
    
    num_results = st.slider("Images to Retrieve", 1, 10, 6)
    
    st.divider()
    
    st.header("AI Intelligence")
    enable_rag = st.checkbox("Enable AI Image Explainer", value=True)
    if enable_rag:
        st.success("✅ AI Explainer Active")
        st.info(
            "The AI will synthesize the metadata of the retrieved images to explain the phenomenon in 2 sentences."
        )

# --- Search Input Area ---
user_query = st.text_input(
    "Search the NASA image archives...", 
    placeholder="e.g., 'Butterfly nebula', 'Blue supergiant star', or 'Pillars of Creation'"
)

# --- Search Logic & UI Display ---
if user_query:
    with st.spinner("Scanning NASA archives..."):
        try:
            # Determine the search mode string for the backend
            current_search_mode = "text" if "Scientific" in base_mode_label else "image"
            
            # Select backend endpoint and prepare payload
            if enable_rag:
                endpoint = "/search/rag"
                # RAG request now includes the specific engine mode (BERT or CLIP)
                payload = {
                    "query": user_query, 
                    "top_k": 3, 
                    "mode": current_search_mode
                }
            elif current_search_mode == "text":
                endpoint = "/search/text"
                payload = {"query": user_query, "top_k": num_results}
            else:
                endpoint = "/search/image"
                payload = {"query": user_query, "top_k": num_results}

            res = requests.post(f"{BACKEND_URL}{endpoint}", json=payload)
            res.raise_for_status()
            data = res.json()

            # --- 1. AI Overview (RAG Results) ---
            if enable_rag:
                st.subheader("AI Image Insights")
                with st.container(border=True):
                    # AI summary based specifically on the top-3 results of the chosen mode
                    st.markdown(f"**Analysis of Retrieved Images:** {data.get('ai_overview', 'Analyzing metadata...')}")
                results_data = data['hybrid_results']
            else:
                results_data = data

            # --- 2. Image Results Grid ---
            if not results_data.get('metadatas') or not results_data['metadatas'][0]:
                st.warning("No images matching your description were found in the current archive.")
            else:
                st.divider()
                st.subheader("Retrieved NASA Imagery")
                
                # Display retrieved images in a grid layout
                cols = st.columns(3)
                for idx, metadata in enumerate(results_data['metadatas'][0]):
                    with cols[idx % 3]:
                        if metadata.get('url'):
                            st.image(metadata['url'], use_container_width=True)
                        
                        st.markdown(f"**{metadata.get('title', 'NASA Observation')}**")
                        
                        # Expandable section for the scientific metadata of the specific image
                        with st.expander("View Image Metadata"):
                            st.write(metadata.get('desc', 'Scientific metadata is being processed for this observation.'))
                            if 'ids' in results_data:
                                st.caption(f"NASA Archive ID: {results_data['ids'][0][idx]}")
                            
        except Exception as e:
            st.error(f"📡 Connection Lost: Unable to reach the discovery backend. ({e})")

# --- Footer ---
st.markdown("---")
st.caption("Multimodal NASA Image Retrieval System | Powered by BERT, CLIP, and Llama 3")