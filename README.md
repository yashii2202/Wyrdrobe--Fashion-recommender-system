# Wyrdrobe: AI Fashion Recommendation System

Upload a photo of a clothing item and Wyrdrobe finds the most visually similar products in a catalogue of 44,000+ fashion items. Pick any result to see suggested items to pair it with.

## Features

- **Visual search:** ResNet50 (ImageNet weights) turns an uploaded photo into a feature vector, and a FAISS index returns the 6 nearest products.
- **Pairing suggestions:** choosing a product shows complementary items (for example T-shirt with jeans, sneakers and a cap), based on a category-to-category rule table.
- **User accounts:** registration and login with PBKDF2-hashed passwords, a demo OTP flow, account settings and account deletion.
- **History:** each search and its recommendations are stored in SQLite, and users can view their search history.

## How it works

```
Uploaded photo
      |
      v
ResNet50 (include_top=False) + GlobalMaxPooling  ->  2048-d feature vector, L2-normalised
      |
      v
FAISS index search (k = 6)  ->  product IDs  ->  SQLite PRODUCT table  ->  results page
      |
      v
"View Product & Pairings"  ->  rule-based category mapping  ->  one random product per paired category
```

## Tech stack

Python, TensorFlow / Keras (ResNet50), FAISS, Flask, SQLite, HTML/CSS (Jinja templates)

## Repository structure

```
wyrdrobe/
|-- ap.py                    # Flask app: auth, upload, recommendation, history, pairings
|-- templates/
|   |-- AIHome.html
|   |-- AIRegister.html
|   |-- AIlogin2.html
|   |-- AIUpload.html
|   |-- AIRecommend.html
|   |-- AIAccountSetting.html
|   |-- history.html
|   `-- productview.html
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Dataset and data files (not included)

The product catalogue comes from a public Kaggle fashion product images dataset (the small version). `https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small` The product images, the SQLite database, the FAISS index (`fashion_index.index`) and the ID map (`id_map.pkl`, 44,441 product IDs) are not stored in this repository because of their size.

To run the app you need these in a project folder, with the paths set at the top of `ap.py`:

| File | Purpose |
|---|---|
| `wyrdrobe.db` | SQLite database with USER, PRODUCT, IMAGE, SEARCH_HISTORY and RECOMMENDATION tables |
| `fashion_index.index` | FAISS index of ResNet50 feature vectors for every product image |
| `id_map.pkl` | List mapping FAISS row numbers to product IDs |
| `static/images/` | Product images |

## Setup

```bash
git clone https://github.com/yashii2202/wyrdrobe.git
cd wyrdrobe
pip install -r requirements.txt
```

1. Edit the path constants at the top of `ap.py` (`DB_PATH`, `INDEX_PATH`, `ID_MAP_PATH`, `UPLOAD_FOLDER`) and set a secret key: `set SECRET_KEY=your-random-string` (Windows) or `export SECRET_KEY=...` (macOS/Linux).
2. Put the data files above in place.
3. Run `python ap.py` and open `http://localhost:5000`.

## Known limitations and roadmap

- [x] Match percentage is computed from the FAISS similarity score (cosine similarity, assuming L2-normalised vectors)
- [x] Upload logging to the IMAGE table fixed (variables were used before being defined)
- [x] `secret_key` read from the `SECRET_KEY` environment variable
- [ ] **Pairings:** outfit suggestions come from a hand-written category mapping covering 10 categories, with a random product picked for each. Next step is colour- and style-aware pairing.
- [ ] **OTP:** the verification flow is a demo that prints codes to the terminal; connect an SMS provider for real use
- [ ] Add the script that builds the FAISS index, a quantitative evaluation of retrieval quality, and example screenshots

## Author

**Yashika Agarwal**, BCA (Hons. with Research), Banasthali Vidyapith
[LinkedIn](https://linkedin.com/in/yashika-agarwal) | yashika.agarwal2226@gmail.com
