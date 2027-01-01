"""Interface Streamlit : poser une question sur l'AI Act, voir la réponse et les articles cités.

Lancement :  streamlit run app.py
Le LLM se choisit par variables d'environnement (LLM_PROVIDER, LLM_MODEL, GROQ_API_KEY...).
"""
from __future__ import annotations

import os
import re
import time

import streamlit as st

from eval.metrics import cited_labels, is_abstention
from src.rag import answer

st.set_page_config(page_title="Assistant AI Act", page_icon="⚖️", layout="wide")

def _labels(chunk: dict) -> set[str]:
    """Libellés exacts d'un extrait (égalité, pas sous-chaîne : « Article 5 » ≠ « Article 50 »)."""
    m = chunk["metadata"]
    return {x.strip() for x in f"{m.get('label', '')} | {m.get('labels', '')}".split("|") if x.strip()}


EXEMPLES = [
    "Est-il interdit de noter des personnes en fonction de leur comportement social ?",
    "Un logiciel d'IA qui filtre les candidatures est-il à haut risque ?",
    "Pendant combien de temps un déployeur doit-il conserver les journaux ?",
    "Mon site utilise un chatbot IA pour répondre aux clients. Dois-je dire que c'est une IA ?",
    "Quel est le montant maximal de l'amende en cas de pratique d'IA interdite ?",
]

with st.sidebar:
    st.header("Réglages")
    variant = st.radio(
        "Stratégie de recherche",
        ["C", "B"],
        format_func=lambda v: {"C": "C — par article + reranker (recommandée)", "B": "B — un passage par article"}[v],
    )
    k = st.slider("Nombre d'extraits fournis au LLM", 3, 8, 5)
    st.caption(f"LLM : `{os.getenv('LLM_PROVIDER', 'anthropic')}` / `{os.getenv('LLM_MODEL', 'défaut')}`")
    st.divider()
    st.caption(
        "Outil de recherche dans le texte du règlement (UE) 2024/1689, "
        "**pas un avis juridique**. Vérifiez toujours l'article cité."
    )

st.title("⚖️ Assistant AI Act")
st.write("Posez une question sur le règlement européen sur l'IA : la réponse cite l'article source.")

cols = st.columns(len(EXEMPLES))
for i, ex in enumerate(EXEMPLES):
    if cols[i].button(ex, key=f"ex{i}", use_container_width=True):
        st.session_state["question"] = ex

question = st.text_area("Votre question", key="question", height=80)

if st.button("Répondre", type="primary", disabled=not question.strip()):
    t0 = time.time()
    try:
        with st.spinner("Recherche des articles et génération de la réponse…"):
            res = answer(question.strip(), variant, k)
    except Exception as e:  # LLM injoignable, index absent, quota...
        st.error(f"Erreur : {e}")
        st.info("Vérifiez que l'index existe (`python -m src.rag B`) et que le LLM est joignable (Ollama lancé, ou clé Groq définie).")
        st.stop()

    texte = res["answer"]
    cites = list(dict.fromkeys(cited_labels(texte)))  # sans doublons, dans l'ordre
    contexts = res["contexts"]

    st.subheader("Réponse")
    if is_abstention(texte):
        st.warning(texte)
        st.caption("Le système indique que les extraits retrouvés ne permettent pas de répondre.")
    else:
        st.markdown(texte)
    st.caption(f"{time.time() - t0:.1f} s · variante {variant}")

    # Articles cités, avec le texte exact retrouvé
    if cites:
        st.subheader("Articles cités")
        for label in cites:
            passages = [c for c in contexts if label in _labels(c)]
            with st.expander(f"📌 {label}", expanded=len(cites) <= 2):
                if passages:
                    for p in passages:
                        st.markdown(p["text"])
                else:
                    st.error(
                        "Cet article est cité par le modèle mais n'apparaît dans aucun extrait retrouvé : "
                        "réponse à vérifier."
                    )

    # Tous les extraits utilisés
    with st.expander(f"Tous les extraits fournis au LLM ({len(contexts)})"):
        for i, c in enumerate(contexts, 1):
            label = c["metadata"].get("label") or c["metadata"].get("labels", "?")
            score = c.get("rerank_score")
            suffix = f" · score reranker {score:.2f}" if score is not None else f" · distance {c['distance']:.3f}"
            st.markdown(f"**{i}. {label}**{suffix}")
            st.text(re.sub(r"\n{3,}", "\n\n", c["text"])[:1200])
            st.divider()
