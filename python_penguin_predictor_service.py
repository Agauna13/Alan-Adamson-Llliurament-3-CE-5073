import numpy as np

'''
Siguiendo el ejemplo del apartado 5.7 de los apuntes, creo la función que nos
permite realizar predicciones sobre los diferentes modelos
'''

def predict_single(penguin, dv, sc, model):
    x = dv.transform([penguin])
    x= sc.transform(x)
    
    #al haber 3 clases y no ser un problema binario, adapto el código para que
    #devuelva la clase con mayor probabilidad y no un umbral fijo en base a sí/no
    #se da de baja un cliente
    y_proba = model.predict_proba(x)
    y_pred = int(np.argmax(y_proba, axis=1)[0])

    return y_pred, y_proba[0]