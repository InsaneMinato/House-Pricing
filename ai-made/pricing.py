import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, median_absolute_error


useful_columns = [
    'Nature mutation',
    'Valeur fonciere',
    'Code postal',
    'Code departement',
    'Type local',
    'Surface reelle bati',
    'Nombre pieces principales',
    'Surface terrain'
]
df = pd.read_csv(
    'data/ValeursFoncieres-2026-S1.csv',
    sep='|',
    encoding='utf-8',
    usecols=useful_columns,
    decimal=',',
    dtype={'Code departement': str, 'Code postal': str}

)

df = df.dropna(subset=['Valeur fonciere',
                        'Surface terrain',
                        'Surface reelle bati',
                        'Nombre pieces principales',
                        'Code postal'])

df = df[df['Nature mutation'] == 'Vente']
df = df[df['Type local'].isin(['Maison', 'Appartement'])]
df = df[df['Code departement'] == '75']



df = df[(df['Valeur fonciere'] <= 1000000) & (df['Valeur fonciere'] >= 1000)]
df = df[(df['Surface reelle bati'] >= 10) & (df['Surface reelle bati'] <= 700)]
df = df.drop(['Nature mutation'], axis=1)

# Split du dataframe (mêmes indices que le split initial)
tr_idx, te_idx = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42)
df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
y_train = df_tr['Valeur fonciere'].to_numpy()
y_test = df_te['Valeur fonciere'].to_numpy()

cat_cols = ['Type local', 'Code postal', 'Code departement']
num_cols = ['Surface reelle bati', 'Nombre pieces principales', 'Surface terrain']

# One-hot sparse : évite la matrice dense de 13 Go (c'était ça qui faisait crasher VS Code)
ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=True)
X_cat_train = ohe.fit_transform(df_tr[cat_cols])
X_cat_test = ohe.transform(df_te[cat_cols])

sc_num = StandardScaler()
X_num_train = sc_num.fit_transform(df_tr[num_cols])
X_num_test = sc_num.transform(df_te[num_cols])

X_train = sparse.hstack([X_cat_train, sparse.csr_matrix(X_num_train)]).tocsr()
X_test = sparse.hstack([X_cat_test, sparse.csr_matrix(X_num_test)]).tocsr()

# Le scaling de y est indispensable pour la convergence de LSQR
sc_y = StandardScaler()
y_train_s = sc_y.fit_transform(y_train.reshape(-1, 1)).ravel()

model = Ridge(alpha=1.0, solver='lsqr')
model.fit(X_train, y_train_s)

y_pred = sc_y.inverse_transform(model.predict(X_test).reshape(-1, 1)).ravel()

print('R² :', r2_score(y_test, y_pred))
print('MAE :', mean_absolute_error(y_test, y_pred))
print('Median AE :', median_absolute_error(y_test, y_pred))
