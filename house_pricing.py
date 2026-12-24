import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, median_absolute_error
from scipy import sparse
from sklearn.linear_model import Ridge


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
#df = df[df['Code departement'].astype(str).str.isnumeric()].copy()
#df['Code departement'] = df['Code departement'].astype(int)

df = df[(df['Valeur fonciere'] <= 1500000) & (df['Valeur fonciere'] >= 1000)]
df = df[(df['Surface reelle bati'] >= 10) & (df['Surface reelle bati'] <= 700)]
df = df.drop(['Nature mutation'], axis=1)

df_encode = pd.get_dummies(df, columns=['Type local', 'Code postal'], dtype=int)

X = df_encode.drop('Valeur fonciere', axis=1)
y= df_encode['Valeur fonciere']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
print(model.score(X_test, y_test))

pred = model.predict(X_test)
print(mean_absolute_error(y_test, pred))
print(median_absolute_error(y_test, pred))
