"""
Streamlit GUI for Keyword Extraction Service
"""
import streamlit as st
import requests
import pandas as pd
import json
import os

# API endpoint
# API_URL = os.getenv("API_URL", "http://keyword-extractor:8008")
API_URL = os.getenv("API_URL", "http://localhost:8008")


def check_api_health():
    """Check if API is available"""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def extract_keywords(text: str, top_k: int = None, config_overrides: dict = None):
    """Call API to extract keywords"""
    payload = {
        "text": text,
        "config_overrides": config_overrides or {}
    }

    if top_k:
        payload["config_overrides"]["top_k"] = top_k

    try:
        response = requests.post(
            f"{API_URL}/extract",
            json=payload,
            timeout=300 # 120
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {e}")
        return None


def main():
    st.set_page_config(
        page_title="Keyword Extraction",
        page_icon="🔑",
        layout="wide"
    )

    st.title("🔑 Keyword Extraction Service")
    st.markdown("Extract keywords and key phrases from Russian scientific texts")

    # Sidebar - Settings
    with st.sidebar:
        st.header("Settings")

        # API Status
        api_status = check_api_health()
        if api_status:
            st.success("API Status: Online")
        else:
            st.error("API Status: Offline")
            st.info(f"API URL: {API_URL}")

        st.divider()

        # Parameters
        st.subheader("Extraction Parameters")

        top_k = st.number_input(
            "Top K keywords",
            min_value=1,
            max_value=250,
            value=50,
            help="Maximum number of keywords to return"
        )

        score_threshold = st.slider(
            "Score threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.05,
            help="Minimum score to keep candidate"
        )

        # st.divider()

        # Advanced options
        # with st.expander("Advanced Options"):
        use_c_value = st.checkbox("Use C-value", value=True)
        use_dependency = st.checkbox("Use Dependency Parsing", value=True)
        if use_dependency:
            dep_max_depth = st.slider(
                "Dependency depth",
                min_value=1,
                max_value=10,
                value=6,
                step=1,
                help="Max depth for dependency traversal"
            )

        use_semantic_merging = st.checkbox("Use Semantic Merging", value=True)
        if use_semantic_merging:
            semantic_merge_threshold = st.slider(
                "Semantic merge threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.95,
                step=0.05,
                help="Cosine similarity threshold for merging"
            )

        use_textrank = st.checkbox("Use TextRank", value=True)
        if use_textrank:
            textrank_window_size = st.slider(
                "Window size",
                min_value=1,
                max_value=10,
                value=5,
                step=1,
                help="TextRank co-occurrence window"
            )
            textrank_damping = st.slider(
                "Damping factor",
                min_value=0.00,
                max_value=1.00,
                value=0.85,
                step=0.05,
                help="TextRank damping factor"
            )
        use_ml_ranker = st.checkbox("Use ML ranker", value=False)

    # Main content - Two columns
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Input Text")

        # Text input
        input_text = st.text_area(
            "Enter text for keyword extraction:",
            height=400,
            placeholder="Paste your Russian scientific text here..."
        )

        # Sample text button
        if st.button("Load Sample Text"):
            sample_text = """
Машинное обучение — это подраздел искусственного интеллекта,
изучающий методы построения алгоритмов, способных обучаться на данных.
Глубокое обучение представляет собой класс алгоритмов машинного обучения,
использующих многослойные нейронные сети. Нейронные сети применяются
для решения задач классификации, регрессии и кластеризации.
Обработка естественного языка является важным направлением
искусственного интеллекта, включающим анализ текстов и извлечение информации.
            """.strip()
            st.session_state['input_text'] = sample_text
            st.rerun()

        # Use session state for sample text
        if 'input_text' in st.session_state:
            input_text = st.session_state['input_text']
            del st.session_state['input_text']
            st.text_area(
                "Enter text for keyword extraction:",
                value=input_text,
                height=400,
                key="text_with_sample"
            )

        # Extract button
        extract_btn = st.button(
            "🔍 Extract Keywords",
            type="primary",
            disabled=not api_status or not input_text
        )

    with col2:
        st.subheader("Extracted Keywords")

        if extract_btn and input_text:
            with st.spinner("Extracting keywords..."):
                # Build config overrides
                config_overrides = {
                    "score_threshold": score_threshold,
                    "semantic_merge_threshold": semantic_merge_threshold,
                    "use_textrank": use_textrank,
                    "use_c_value": use_c_value,
                    "use_dependency_parsing": use_dependency,
                    "use_semantic_merging": use_semantic_merging,
                    "use_ml_ranker": use_ml_ranker,

                    "dep_max_depth": dep_max_depth,
                    "textrank_window_size": textrank_window_size,
                    "textrank_damping": textrank_damping,
                }

                result = extract_keywords(input_text, top_k, config_overrides)

                if result:
                    st.session_state['result'] = result

        # Display results
        if 'result' in st.session_state:
            result = st.session_state['result']

            # Processing info
            meta = result.get('processing_meta', {})
            st.info(
                f"Found **{meta.get('total_candidates', 0)}** keywords "
                f"in **{meta.get('time_seconds', 0):.2f}s**"
            )

            # Keywords table
            keywords = result.get('keywords', [])

            if keywords:
                # Create DataFrame
                df_data = []
                for i, kw in enumerate(keywords, 1):
                    df_data.append({
                        '#': i,
                        'Keyword': kw.get('normalized_surface_form', ''),
                        'Score': round(kw.get('score', 0), 4),
                        'TF-IDF': round(kw.get('features', {}).get('tfidf', 0), 2),
                        'C-value': round(kw.get('features', {}).get('c_value', 0), 2),
                        'TextRank': round(kw.get('features', {}).get('textrank', 0), 4),
                        'Origin': ', '.join(kw.get('origin', []))
                    })

                df = pd.DataFrame(df_data)

                # Display table
                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )

                # Download buttons
                col_dl1, col_dl2 = st.columns(2)

                with col_dl1:
                    # Download as CSV
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download CSV",
                        data=csv,
                        file_name="keywords.csv",
                        mime="text/csv"
                    )

                with col_dl2:
                    # Download as JSON
                    json_str = json.dumps(result, ensure_ascii=False, indent=2)
                    st.download_button(
                        label="📥 Download JSON",
                        data=json_str,
                        file_name="keywords.json",
                        mime="application/json"
                    )

                # Expandable raw JSON
                with st.expander("View Raw JSON Response"):
                    st.json(result)
            else:
                st.warning("No keywords extracted")

    # Footer
    st.divider()
    st.markdown(
        "<div style='text-align: center; color: gray;'>"
        "Keyword Extraction Service v0.3.0 | "
        "Built with Streamlit"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
