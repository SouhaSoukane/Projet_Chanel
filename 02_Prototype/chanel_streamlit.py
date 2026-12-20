# Interface Streamlit du projet Chanel
import os
import math
from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

st.set_page_config(page_title="Chanel | Recherche multimodale", layout="wide")

def filter_catalog(catalog, categories=None, price_range=None):
    """Filtrer les produits avant le calcul des similarités."""
    selected = catalog
    if categories:
        selected = selected[selected['category1_code'].isin(categories)]
    if price_range is not None:
        low, high = price_range
        if low > high:
            raise ValueError('Le prix minimum doit être inférieur ou égal au maximum.')
        prices = pd.to_numeric(selected['price'], errors='coerce')
        selected = selected[prices.between(low, high, inclusive='both')]
    return selected.copy()


@st.cache_resource(show_spinner="Chargement des modèles et du catalogue…")
def load_engine(project_root):
    from pathlib import Path
    import json
    import numpy as np
    import pandas as pd
    import joblib
    import torch
    import torch.nn.functional as F
    from scipy.sparse import load_npz
    from sklearn.metrics.pairwise import cosine_similarity
    from PIL import Image
    from transformers import CLIPVisionModelWithProjection, CLIPProcessor
    from sentence_transformers import SentenceTransformer

    ROOT = Path(project_root)
    CLIP_DIR = ROOT
    TEXT_DIR = ROOT / 'Descripteurs_textuels'
    SBERT_DIR = TEXT_DIR
    CAT = ROOT / 'Catalogue'

    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    manifest_path = CAT / 'final_manifest.json'
    assert manifest_path.is_file(), 'Manifeste absent. Décompresser le dossier complet.'
    manifest = json.loads(manifest_path.read_text())
    config_path = CAT / 'fusion_config_final.json'
    assert config_path.is_file(), 'Configuration de fusion absente.'
    config = json.loads(config_path.read_text())

    required = [CLIP_DIR / manifest['model_dir'], CLIP_DIR / manifest['embeddings'],
                CLIP_DIR / manifest['catalog'], TEXT_DIR / 'tfidf_model.joblib',
                TEXT_DIR / 'tfidf_embeddings.npz', CAT / 'df_tfidf_final.parquet',
                TEXT_DIR / 'Sentence_BERT', SBERT_DIR / 'sbert_embeddings_enriched.npy',
                CAT / 'df_sbert_final.parquet', CAT / 'df_deduplicated.parquet']
    missing = [str(p) for p in required if not p.exists()]
    assert not missing, 'Fichiers manquants : ' + str(missing)
    assert manifest['training_source'] == 'original' and manifest['embedding_dim'] == 512


    # P2 — Chargement des descripteurs et des produits
    visual = pd.read_parquet(CLIP_DIR / manifest['catalog']).reset_index(drop=True)
    text = pd.read_parquet(CAT / 'df_tfidf_final.parquet').reset_index(drop=True)
    sbert = pd.read_parquet(CAT / 'df_sbert_final.parquet').reset_index(drop=True)
    base = pd.read_parquet(CAT / 'df_deduplicated.parquet').reset_index(drop=True)

    visual["clip_local_path"] = visual.clip_local_path.map(lambda x: str(ROOT / x))
    Xv = np.load(CLIP_DIR / manifest['embeddings'])
    Xt = load_npz(TEXT_DIR / 'tfidf_embeddings.npz').tocsr()
    Xs = np.load(SBERT_DIR / 'sbert_embeddings_enriched.npy')
    vectorizer = joblib.load(TEXT_DIR / 'tfidf_model.joblib')

    for frame, X in [(visual, Xv), (text, Xt), (sbert, Xs)]:
        assert frame.product_code.notna().all() and frame.product_code.is_unique
        assert len(frame) == X.shape[0]
        assert set(frame.product_code) <= set(base.product_code)
    assert base.product_code.is_unique
    assert Xv.shape[1] == 512 and Xs.shape[1] == 384
    assert Xt.shape[1] == len(vectorizer.vocabulary_)
    assert np.isfinite(Xv).all() and np.isfinite(Xs).all() and np.isfinite(Xt.data).all()
    assert set(text.product_code) == set(sbert.product_code) == set(base.product_code)
    assert text.set_index('product_code').title_enriched.equals(
        sbert.set_index('product_code').loc[text.product_code, 'title_enriched'])



    # P3 — Catalogue multimodal et correspondance des indices
    catalog = base.drop(columns=['title_original', 'title_enriched', 'clip_local_path', 'image_source'], errors='ignore').merge(
        text[['product_code', 'title_original', 'title_enriched']],
        on='product_code', how='left', validate='one_to_one')
    catalog = catalog.merge(visual[['product_code', 'clip_local_path', 'image_source']],
                            on='product_code', how='left', validate='one_to_one')
    for col, frame in [('visual_idx', visual), ('tfidf_idx', text), ('sbert_idx', sbert)]:
        mapping = pd.Series(np.arange(len(frame)), index=frame.product_code)
        catalog[col] = catalog.product_code.map(mapping).astype('Int64')
        labels = frame.set_index('product_code').category2_code
        assert (catalog.loc[catalog[col].notna(), 'product_code'].map(labels).to_numpy() ==
                catalog.loc[catalog[col].notna(), 'category2_code'].to_numpy()).all()

    assert catalog.product_code.is_unique
    assert {"category1_code", "price"} <= set(catalog.columns)
    assert catalog.title_enriched.notna().all()
    assert catalog.tfidf_idx.notna().all() and catalog.sbert_idx.notna().all()


    # P4 — Chargement des encodeurs finaux
    processor = CLIPProcessor.from_pretrained(CLIP_DIR / manifest['model_dir'], local_files_only=True)
    clip = CLIPVisionModelWithProjection.from_pretrained(CLIP_DIR / manifest['model_dir'], local_files_only=True).to(DEVICE).eval()
    sbert_model = SentenceTransformer(str(TEXT_DIR / 'Sentence_BERT'), device=DEVICE)

    @torch.inference_mode()
    def encode_image(image):
        pixels = processor(images=image.convert('RGB'), return_tensors='pt')['pixel_values'].to(DEVICE)
        z = clip(pixel_values=pixels).image_embeds.float()
        return F.normalize(z, dim=-1).cpu().numpy()

    def encode_text(query, method):
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Saisir une description non vide.')
        if method == 'TF-IDF':
            z = vectorizer.transform([query])
            if z.nnz == 0:
                raise ValueError('Aucun terme reconnu par TF-IDF. Essayer Sentence-BERT.')
            return z
        if method == 'Sentence-BERT':
            return sbert_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        raise ValueError('Méthode textuelle inconnue.')



    # P5 — Recherche visuelle, textuelle et combinée

    def recommend(image=None, query=None, method='Sentence-BERT', alpha=None, k=10, exclude_code=None,
                  categories=None, price_range=None):
        if image is None and query is None:
            raise ValueError('Fournir une image ou un texte.')
        if method not in ('TF-IDF', 'Sentence-BERT'):
            raise ValueError('Méthode inconnue.')
        if not isinstance(k, int) or k < 1:
            raise ValueError('k doit être un entier positif.')
        if alpha is None:
            alpha = config['alpha_tfidf' if method == 'TF-IDF' else 'alpha_sbert']
        if not 0 <= alpha <= 1:
            raise ValueError('Alpha doit être compris entre 0 et 1.')
        # Aux extrémités, utiliser uniquement la modalité demandée.
        if image is not None and query is not None:
            if alpha == 0: image = None
            elif alpha == 1: query = None
        col = 'tfidf_idx' if method == 'TF-IDF' else 'sbert_idx'
        selected = filter_catalog(catalog, categories, price_range)
        if image is not None:
            selected = selected[selected.visual_idx.notna()]
        if query is not None:
            selected = selected[selected[col].notna()]
        if exclude_code is not None:
            selected = selected[selected.product_code != exclude_code]
        selected = selected.copy()
        if selected.empty:
            return selected
        if image is not None:
            selected['score_visuel'] = cosine_similarity(encode_image(image), Xv[selected.visual_idx.to_numpy(dtype=int)])[0]
        if query is not None:
            matrix = Xt if method == 'TF-IDF' else Xs
            selected['score_textuel'] = cosine_similarity(encode_text(query, method), matrix[selected[col].to_numpy(dtype=int)])[0]
        if image is not None and query is not None:
            selected['score_final'] = alpha * selected.score_visuel + (1-alpha) * selected.score_textuel
        elif image is not None:
            selected['score_final'] = selected.score_visuel
        else:
            selected['score_final'] = selected.score_textuel
            if method == 'TF-IDF':
                selected = selected[selected.score_final > 0]  # ne pas afficher de faux résultats lexicaux
        return selected.sort_values(['score_final','product_code'], ascending=[False, True]).head(k).reset_index(drop=True)


    return catalog, config, recommend, DEVICE

root = Path(__file__).resolve().parents[1] / "03_Modeles_et_donnees"
st.markdown("# C H A N E L")
try:
    catalog, config, recommend, device = load_engine(root)
except Exception as exc:
    st.error(f"Impossible de charger le moteur : {exc}")
    st.stop()

with st.sidebar:
    st.header("Paramètres")
    mode = st.radio("Mode de recherche", ["Image", "Texte", "Image + texte"], index=2)
    method = "Sentence-BERT"
    if mode != "Image":
        method = st.radio("Descripteur textuel", ["TF-IDF", "Sentence-BERT"], index=1)
        st.caption("Sentence-BERT : recherche multilingue. TF-IDF : recherche lexicale.")
    alpha = float(config["alpha_tfidf" if method == "TF-IDF" else "alpha_sbert"])
    if mode == "Image + texte":
        alpha = st.slider("Coefficient visuel α", 0.0, 1.0, alpha, 0.1)
        st.caption(f"Image : {alpha:.0%} · Texte : {1-alpha:.0%}")
    k = st.selectbox("Nombre de recommandations", [5, 10, 20], index=1)
    st.divider()
    st.header("Filtres")
    categories = st.multiselect(
        "Catégorie principale",
        options=sorted(catalog["category1_code"].dropna().unique().tolist()),
        default=[],
        help="Ne rien sélectionner pour rechercher dans toutes les catégories."
    )
    price_range = None
    if st.checkbox("Filtrer par prix", value=False):
        prices = pd.to_numeric(catalog["price"], errors="coerce")
        prices = prices[prices.notna() & prices.abs().lt(float("inf"))]
        if prices.empty:
            st.warning("Aucun prix exploitable dans le catalogue.")
        else:
            min_price = math.floor(prices.min())
            max_price = math.ceil(prices.max())
            if min_price == max_price:
                price_range = (min_price, max_price)
                st.caption(f"Prix disponible : {min_price} €")
            else:
                price_range = st.slider(
                    "Budget (€)", min_value=min_price, max_value=max_price,
                    value=(min_price, max_price), step=1
                )
            st.caption("Les produits sans prix renseigné sont exclus si ce filtre est activé.")
    eligible = filter_catalog(catalog, categories, price_range)
    if mode == "Image" or (mode == "Image + texte" and alpha > 0):
        eligible = eligible[eligible.visual_idx.notna()]
    if mode == "Texte" or (mode == "Image + texte" and alpha < 1):
        idx_col = "tfidf_idx" if method == "TF-IDF" else "sbert_idx"
        eligible = eligible[eligible[idx_col].notna()]
    st.caption(f"{len(eligible)} produit(s) candidat(s) avant classement.")
    st.divider()
    st.caption(f"{len(catalog)} produits · {catalog.visual_idx.notna().sum()} indexés visuellement · {device.upper()}")

# Une modalité de poids nul n'a pas besoin d'être fournie.
need_image = mode == "Image" or (mode == "Image + texte" and alpha > 0)
need_text = mode == "Texte" or (mode == "Image + texte" and alpha < 1)
image = None
query = None
exclude_code = None
if need_image:
    source = st.radio("Source de l'image", ["Importer une image", "Produit du catalogue"], horizontal=True)
    if source == "Importer une image":
        upload = st.file_uploader("Image du produit", type=["jpg", "jpeg", "png", "webp"])
        if upload is not None:
            try:
                with Image.open(upload) as im:
                    image = ImageOps.exif_transpose(im).convert("RGB")
            except Exception:
                st.error("Image illisible. Choisir un autre fichier.")
    else:
        choices = catalog[catalog.visual_idx.notna()].copy()
        choices = choices[choices.clip_local_path.map(lambda p: isinstance(p, str) and Path(p).is_file())]
        if choices.empty:
            st.warning("Aucune image disponible dans le cache.")
        else:
            items = choices.set_index("product_code")
            code = st.selectbox("Choisir un produit", items.index.tolist(), format_func=lambda c: f"{c} — {items.at[c, 'title_original']}")
            try:
                with Image.open(items.at[code, "clip_local_path"]) as im:
                    image = im.convert("RGB")
                exclude_code = code
            except Exception:
                st.error("Image du catalogue illisible.")
    if image is not None:
        preview = image.copy()
        preview.thumbnail((260, 260))
        st.image(preview, caption="Image de la requête")
if need_text:
    query = st.text_input("Description du produit", placeholder="Ex. : un sac noir en cuir matelassé")

if st.button("Rechercher", type="primary"):
    if need_image and image is None:
        st.warning("Importer une image ou choisir un produit.")
    elif need_text and not (query or "").strip():
        st.warning("Saisir une description.")
    else:
        try:
            with st.spinner("Recherche des produits similaires…"):
                result = recommend(
                    image=image, query=query, method=method, alpha=alpha,
                    k=k, exclude_code=exclude_code, categories=categories,
                    price_range=price_range
                )
            if len(result) < k:
                st.warning(f"{len(result)} résultat(s) disponible(s) sur {k} demandé(s). Élargir les filtres si nécessaire. " + ("Essayer Sentence-BERT ou reformuler la requête." if method == "TF-IDF" and need_text else ""))
            if result.empty:
                st.info("Aucun résultat correspondant. Élargir les filtres ou reformuler la requête.")
            else:
                st.subheader(f"{len(result)} recommandations")
                st.caption("Les scores cosinus ne sont pas des probabilités. Les images synthétiques sont signalées.")
                for start in range(0, len(result), 3):
                    for col, (_, row) in zip(st.columns(3), result.iloc[start:start+3].iterrows()):
                        with col:
                            with st.container(border=True):
                                path = row.get("clip_local_path")
                                shown = False
                                if isinstance(path, str) and Path(path).is_file():
                                    try:
                                        with Image.open(path) as im:
                                            thumb = im.convert("RGB")
                                            thumb.thumbnail((350, 350))
                                        st.image(thumb, use_container_width=True)
                                        shown = True
                                    except Exception:
                                        pass
                                if not shown:
                                    st.caption("Image non disponible dans le cache")
                                st.markdown(f"**{row['product_code']}**")
                                st.write(str(row["title_original"]))
                                st.caption(f"{row['category1_code']} · {row['category2_code']}")
                                price = row.get("price")
                                if pd.notna(price):
                                    st.write(f"Prix : {price} €")
                                if isinstance(row.get("image_source"), str) and row["image_source"] == "generated":
                                    st.caption("Image synthétique")
                                st.metric("Score final", f"{row['score_final']:.4f}")
                                for c, name in [("score_visuel", "Visuel"), ("score_textuel", "Texte")]:
                                    if c in row and pd.notna(row[c]):
                                        st.caption(f"{name} : {row[c]:.4f}")
                                with st.expander("Description enrichie"):
                                    st.write(str(row["title_enriched"]))
                with st.expander("Tableau des résultats"):
                    cols = ["product_code", "category1_code", "category2_code", "price", "image_source", "score_visuel", "score_textuel", "score_final"]
                    st.dataframe(result[[c for c in cols if c in result]].round(4), hide_index=True)
        except Exception as exc:
            st.error(str(exc))
