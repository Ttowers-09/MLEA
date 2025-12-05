from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier


#Definimos los modelos que como equipo vamos a utilizar
def get_available_models():
    return [
        "LinearRegression",
        "LogisticRegression",
        "KNN",
        "SVC",
        "RandomForest",
        "GradientBoosting",
        "XGBoost",
        "XGBoostV2",
    ]

#Esta funcion nos va a ayhudar a crear los modelos de manera mas ordenada
def create_model(name: str):
    #Eliminamos espacios en blanco 
    name = name.strip()

    if name == "LinearRegression":
        return LinearRegression()

    if name == "LogisticRegression":
        #Aca devolvemos una instancia de LogisticRegression con parametros especificos
        #MAX ITER SON LAS ITERACIONES Y SE USA UN VALOR ALTO PARA EVITAR CONVERGENCIAS
        #Solver es el algoritmo numerico usado para optimizar funcion de costes, sirve para problemas multiclase 
        #Multi_class indica que es un problema de clasificacion multiclase 
        return LogisticRegression(
            max_iter=2000, solver="lbfgs", multi_class="multinomial"
        )

    if name == "KNN":
        #usamos 9 vecinos para decidir la clase, que clase es mas frecuente entre esos 9
        return KNeighborsClassifier(n_neighbors=9)

    if name == "SVC":
        #Evitamos que de probabilidades asi no se vuelve tan lento y gamma sirve para ajustar la influencia de los puntos se ajusta automaticamente a nuestro modelo
        return SVC(probability=False, gamma="scale")

    if name == "RandomForest":
        #Usamos las semilla constante 50 para asegurar reproducibilidad y 300 arboles en el bosque
        return RandomForestClassifier(
            n_estimators=300, random_state=50
        )

    if name == "GradientBoosting":
        #Usamos las semilla constante 50 para asegurar reproducibilidad y 300 arboles en el bosque
        return GradientBoostingClassifier(
            n_estimators=300, random_state=50
        )

    if name == "XGBoost":
        return XGBClassifier(
            #cantidad de arboles - aumentado para mayor capacidad
            n_estimators=800,
            #velocidad de aprendizaje lento pero estable
            learning_rate=0.02,
            #profundidad de los arboles - reducida para evitar overfitting
            max_depth=6,
            #cada arbol usa el 80% de los datos para entrenar
            subsample=0.85,
            #submuestreo de features por árbol - más conservador
            colsample_bytree=0.75,
            #submuestreo de features por nivel
            colsample_bylevel=0.75,
            # regularización L2 más fuerte para reducir overfitting
            reg_lambda=2.0,
            # regularización L1 para feature selection
            reg_alpha=0.5,
            # min_child_weight más alto para evitar overfitting
            min_child_weight=3,
            # gamma para poda de árbol - mayor = más conservador
            gamma=0.2,
            #semilla para reproducibilidad
            random_state=50,
            #metrica multioclase logloss
            eval_metric="mlogloss",
            # early stopping implícito
            n_jobs=-1,
        )

    if name == "XGBoostV2":
        # Versión alternativa con enfoque en reducir overfitting aún más
        return XGBClassifier(
            n_estimators=1000,
            learning_rate=0.015,  # Más lento para aprender mejor
            max_depth=5,  # Más shallow para mejor generalización
            subsample=0.8,
            colsample_bytree=0.7,
            colsample_bylevel=0.7,
            reg_lambda=3.0,  # Regularización L2 más agresiva
            reg_alpha=1.0,   # Regularización L1 más agresiva
            min_child_weight=5,  # Aún más conservador
            gamma=0.3,
            random_state=42,  # Diferente seed para diversidad
            eval_metric="mlogloss",
            n_jobs=-1,
        )

    #En caso de que el modelo no este en la lista lanzamos un error y mostramos los modelos disponibles
    raise ValueError(
        f"Modelo '{name}' no reconocido. Modelos disponibles: {get_available_models()}"
    )
