# Classe de preparacao dos dados que se encaixa num Pipeline da Scikit-Learn.
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# variaveis que entram no modelo
num = ["idade_anos", "NU_CONTATO", "dias_diag_trat"]
cat = ["CS_SEXO", "CS_RACA", "CS_ESCOL_N", "SG_UF_NOT", "RAIOX_TORA", "TESTE_TUBE",
       "BACILOSC_E", "HIV", "AGRAVAIDS", "AGRAVALCOO", "AGRAVDIABE", "AGRAVDOENC",
       "AGRAVDROGA", "AGRAVTABAC", "TRAT_SUPER", "ANT_RETRO", "BENEF_GOV",
       "POP_RUA", "POP_LIBER", "POP_IMIG", "POP_SAUDE"]


class PreparadorTB(BaseEstimator, TransformerMixin):
    # cria a feature de atraso ate o tratamento e ajeita as categoricas.
    # herda de BaseEstimator/TransformerMixin -> encaixa direto num Pipeline.
    def fit(self, X, y=None):
        return self  # nao precisa aprender nada nesta etapa

    def transform(self, X):
        X = X.copy()
        X["DT_DIAG"]    = pd.to_datetime(X["DT_DIAG"], errors="coerce")
        X["DT_INIC_TR"] = pd.to_datetime(X["DT_INIC_TR"], errors="coerce")
        X["dias_diag_trat"] = (X["DT_INIC_TR"] - X["DT_DIAG"]).dt.days
        for c in cat:
            X[c] = X[c].fillna("ignorado").astype(str)
        return X[num + cat]

    def get_feature_names_out(self, input_features=None):
        return np.array(num + cat)


def montar_transformador():
    # normaliza as numericas e faz one-hot nas categoricas
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), cat),
    ], verbose_feature_names_out=False)
