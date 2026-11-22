"""Valida el CSV del programa MPI contra CountVectorizer de sklearn (el del notebook).
Uso: python scripts/validar_sklearn.py <urls.txt> <salida.csv>
Lee los libros ya descargados en libros/ en el mismo orden que urls.txt."""
import sys
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

urls, csv = sys.argv[1], sys.argv[2]
nombres = []
for linea in open(urls, encoding="utf-8"):
    t = linea.split()
    if not t or t[0].startswith("#"):
        continue
    nombres.append(t[1] if len(t) > 1 else t[0].rsplit("/", 1)[1].rsplit(".", 1)[0])

corpus = [open(f"libros/{n}.txt", "r", encoding="utf-8").read() for n in nombres]
cv = CountVectorizer(min_df=0.0, max_df=1.0)
esperada = cv.fit_transform(corpus).toarray()
vocab = cv.get_feature_names_out()

df = pd.read_csv(csv, index_col=0, keep_default_na=False)
ok_vocab = list(df.columns) == list(vocab)
ok_filas = list(df.index) == nombres
ok_matriz = ok_vocab and np.array_equal(df.values, esperada)
print(f"libros: {len(nombres)} | vocabulario sklearn: {len(vocab)} | vocabulario CSV: {df.shape[1]}")
print("mismo vocabulario y orden:", ok_vocab)
print("mismos renglones:", ok_filas)
print("matriz identica a sklearn:", ok_matriz)
if not ok_matriz and ok_vocab is False:
    a, b = set(vocab), set(df.columns)
    print("solo en sklearn:", sorted(a - b)[:15])
    print("solo en CSV    :", sorted(b - a)[:15])
sys.exit(0 if ok_matriz else 1)
