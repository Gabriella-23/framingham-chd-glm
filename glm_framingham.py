# Projet GLM - ESILV
# Risque de maladie coronarienne a 10 ans (TenYearCHD), Framingham Heart Study
# Usage : python glm_framingham.py
# Il faut framingham_glm_propre.xlsx (onglet Donnees_Nettoyees_Stats) dans le dossier,
# ou le framingham.csv brut de Kaggle (le nettoyage est alors refait par le script).

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.metrics import roc_auc_score,roc_curve,brier_score_loss

GRAINE=42
CIBLE="TenYearCHD"
EXPLICATIVES=["male","age","education","currentSmoker","cigsPerDay","BPMeds",
              "prevalentStroke","prevalentHyp","diabetes","totChol","sysBP",
              "diaBP","BMI","heartRate","glucose"]
BLEU="#1f4e79"
BLEU_CLAIR="#9dc3e6"


# 1. Chargement et nettoyage

def nettoyer(df):
    df=df.drop_duplicates().copy()
    # glucose : mediane selon le statut diabetique (78 vs 145 mg/dL)
    med_glu=df.groupby("diabetes")["glucose"].transform("median")
    df["glucose"]=df["glucose"].fillna(med_glu)
    # cigsPerDay : les NA sont tous des fumeurs, on prend la mediane des fumeurs
    fumeur=df["currentSmoker"]==1
    med_fum=df.loc[fumeur,"cigsPerDay"].median()
    df.loc[fumeur,"cigsPerDay"]=df.loc[fumeur,"cigsPerDay"].fillna(med_fum)
    df["BPMeds"]=df["BPMeds"].fillna(df["BPMeds"].mode()[0])
    for col in ["education","totChol","BMI","heartRate"]:
        df[col]=df[col].fillna(df[col].median())
    return df


def charger():
    if os.path.exists("framingham_glm_propre.xlsx"):
        df=pd.read_excel("framingham_glm_propre.xlsx",sheet_name="Donnees_Nettoyees_Stats",usecols="A:P")
    else:
        df=nettoyer(pd.read_csv("framingham.csv"))
    return df


def verifier_coherence(df):
    print("Doublons :",df.duplicated().sum())
    print("NA restants :",int(df.isna().sum().sum()))
    print("sysBP > diaBP partout :",(df["sysBP"]>df["diaBP"]).all())
    print("BPMeds=1 => prevalentHyp=1 :",(df.loc[df["BPMeds"]==1,"prevalentHyp"]==1).all())
    print("non-fumeurs a 0 cig/j :",(df.loc[df["currentSmoker"]==0,"cigsPerDay"]==0).all())
    print("Taux de cas positifs : {:.2%}".format(df[CIBLE].mean()))


# 2. Dependances entre variables

def correlations(df):
    corr=df[EXPLICATIVES+[CIBLE]].corr()
    print("\nCorrelation avec la cible :")
    print(corr[CIBLE].drop(CIBLE).sort_values(ascending=False).round(3))
    paires=corr.loc[EXPLICATIVES,EXPLICATIVES].abs().where(np.triu(np.ones((15,15)),1).astype(bool)).stack()
    print("\nPaires les plus correlees :")
    print(paires.sort_values(ascending=False).head(5).round(3))
    return corr


def vif(df):
    X=sm.add_constant(df[EXPLICATIVES])
    v=pd.Series([variance_inflation_factor(X.values,i) for i in range(1,X.shape[1])],index=EXPLICATIVES)
    print("\nVIF :")
    print(v.sort_values(ascending=False).round(2))
    return v


# 3. Modelisation GLM binomial

def ajuster(variables,data,lien=None):
    lien=lien or sm.families.links.Logit()
    formule=CIBLE+"~"+"+".join(variables)
    return smf.glm(formule,data=data,family=sm.families.Binomial(link=lien)).fit()


def comparer_liens(df):
    liens={"logit":sm.families.links.Logit(),
           "probit":sm.families.links.Probit(),
           "cloglog":sm.families.links.CLogLog()}
    print("\nComparaison des fonctions de lien :")
    for nom,lien in liens.items():
        m=ajuster(EXPLICATIVES,df,lien)
        print(f"{nom:8s} AIC={m.aic:.2f}  BIC={m.bic_llf:.2f}")


def backward_aic(variables,data):
    gardees=list(variables)
    aic_actuel=ajuster(gardees,data).aic
    print(f"\nModele complet : AIC={aic_actuel:.2f}")
    while len(gardees)>1:
        essais={v:ajuster([w for w in gardees if w!=v],data).aic for v in gardees}
        candidat=min(essais,key=essais.get)
        if essais[candidat]>=aic_actuel:
            break
        aic_actuel=essais[candidat]
        gardees.remove(candidat)
        print(f"on retire {candidat:16s} AIC={aic_actuel:.2f}")
    return gardees


def test_rapport_vraisemblance(m_complet,m_reduit):
    dD=m_reduit.deviance-m_complet.deviance
    ddl=int(m_complet.df_model-m_reduit.df_model)
    p=stats.chi2.sf(dD,ddl)
    print(f"\nLRT : Delta D={dD:.2f}, ddl={ddl}, p={p:.4f}")
    return dD,ddl,p


def odds_ratios(modele,unites):
    ic=modele.conf_int()
    lignes=[]
    for v in modele.params.index.drop("Intercept"):
        u=unites.get(v,1)
        lignes.append({"variable":v,"unite":u,
                       "OR":np.exp(modele.params[v]*u),
                       "IC_bas":np.exp(ic.loc[v,0]*u),
                       "IC_haut":np.exp(ic.loc[v,1]*u),
                       "p":modele.pvalues[v]})
    tab=pd.DataFrame(lignes)
    print("\nOdds ratios :")
    print(tab.round(4).to_string(index=False))
    return tab


# 4. Diagnostics

def hosmer_lemeshow(y,p,g=10):
    d=pd.DataFrame({"y":np.asarray(y),"p":np.asarray(p)})
    d["groupe"]=pd.qcut(d["p"],g,labels=False,duplicates="drop")
    t=d.groupby("groupe").agg(obs=("y","sum"),att=("p","sum"),n=("y","size"))
    hl=((t["obs"]-t["att"])**2/(t["att"]*(1-t["att"]/t["n"]))).sum()
    return hl,stats.chi2.sf(hl,len(t)-2)


def diagnostics(modele):
    phi=modele.pearson_chi2/modele.df_resid
    hl,p_hl=hosmer_lemeshow(modele.model.endog,modele.fittedvalues)
    cook=modele.get_influence().cooks_distance[0]
    print(f"\nDispersion de Pearson : {phi:.4f}")
    print(f"Hosmer-Lemeshow : chi2={hl:.2f}, p={p_hl:.4f}")
    print(f"Distance de Cook max : {cook.max():.3f}")
    return phi,p_hl,cook


# 5. Validation et seuil de decision

def valider(df,variables):
    train,test=train_test_split(df,test_size=0.2,stratify=df[CIBLE],random_state=GRAINE)
    m=ajuster(variables,train)
    proba=m.predict(test)
    auc=roc_auc_score(test[CIBLE],proba)
    brier=brier_score_loss(test[CIBLE],proba)
    print(f"\nAUC test={auc:.3f}  Brier={brier:.3f}")

    aucs=[]
    for i_tr,i_te in StratifiedKFold(10,shuffle=True,random_state=GRAINE).split(df,df[CIBLE]):
        mk=ajuster(variables,df.iloc[i_tr])
        aucs.append(roc_auc_score(df[CIBLE].iloc[i_te],mk.predict(df.iloc[i_te])))
    print(f"AUC CV 10-fold={np.mean(aucs):.3f} +/- {np.std(aucs):.3f}")

    fpr,tpr,seuils=roc_curve(test[CIBLE],proba)
    k=np.argmax(tpr-fpr)
    print(f"Seuil de Youden={seuils[k]:.3f}  sensibilite={tpr[k]:.1%}  specificite={1-fpr[k]:.1%}")
    pred05=(proba>=0.5).astype(int)
    sens05=pred05[test[CIBLE]==1].mean()
    print(f"Sensibilite au seuil 0,5={sens05:.1%}")
    return fpr,tpr,k,auc


# 6. Figures

def figure_roc(fpr,tpr,k,auc):
    fig,ax=plt.subplots(figsize=(5,5))
    ax.plot(fpr,tpr,color=BLEU,lw=2,label=f"Modele final (AUC={auc:.3f})")
    ax.plot([0,1],[0,1],ls="--",color="grey",lw=1)
    ax.scatter(fpr[k],tpr[k],color=BLEU,zorder=3)
    ax.annotate("seuil de Youden",(fpr[k],tpr[k]),xytext=(fpr[k]+0.08,tpr[k]-0.1))
    ax.set_xlabel("1 - specificite")
    ax.set_ylabel("Sensibilite")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig("roc.png",dpi=200)


def figure_or(tab):
    tab=tab.sort_values("OR")
    fig,ax=plt.subplots(figsize=(6,4))
    y=np.arange(len(tab))
    ax.errorbar(tab["OR"],y,xerr=[tab["OR"]-tab["IC_bas"],tab["IC_haut"]-tab["OR"]],
                fmt="o",color=BLEU,ecolor=BLEU_CLAIR,capsize=3)
    ax.axvline(1,color="grey",ls="--",lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(tab["variable"])
    ax.set_xscale("log")
    ax.set_xlabel("Odds ratio (echelle log)")
    fig.tight_layout()
    fig.savefig("odds_ratios.png",dpi=200)


if __name__=="__main__":
    df=charger()
    verifier_coherence(df)
    correlations(df)
    vif(df)

    comparer_liens(df)
    m_complet=ajuster(EXPLICATIVES,df)
    retenues=backward_aic(EXPLICATIVES,df)
    print("Variables retenues :",retenues)
    m_final=ajuster(retenues,df)
    print(m_final.summary())
    test_rapport_vraisemblance(m_complet,m_final)

    unites={"age":10,"cigsPerDay":20,"sysBP":20,"glucose":20,"totChol":40}
    tab_or=odds_ratios(m_final,unites)
    diagnostics(m_final)

    fpr,tpr,k,auc=valider(df,retenues)
    figure_roc(fpr,tpr,k,auc)
    figure_or(tab_or)
