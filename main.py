import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    non_zero_mask = y_true != 0
    return np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100

def create_dataset(dataset, look_back=1):
    dataX, dataY = [], []
    for i in range(len(dataset)-look_back):
        a = dataset[i:(i+look_back), 0]
        dataX.append(a)
        dataY.append(dataset[i + look_back, 0])
    return np.array(dataX), np.array(dataY)

def run_model_for_country(country_name, country_code):
    print(f"Running model for {country_name}...")

    try:
        df = pd.read_csv('API_SL.UEM.TOTL.ZS_DS2_en_csv_v2_25091.csv', header=2)
    except FileNotFoundError:
        print("Error: The data file 'API_SL.UEM.TOTL.ZS_DS2_en_csv_v2_25091.csv' was not found.")
        print("Please make sure the file is in the same directory as the script.")
        return

    country_data = df[df['Country Code'] == country_code]
    
    if country_data.empty:
        print(f"No data found for {country_name} ({country_code}). Skipping.")
        return

    # O artigo usa dados de 1983 a 2019
    years = [str(y) for y in range(1983, 2020)]
    unemployment_data = country_data[years].T
    unemployment_data.columns = ['Unemployment Rate']
    
    unemployment_data = unemployment_data.ffill().bfill() 

    dataset = unemployment_data.values.astype('float32')

    scaler = MinMaxScaler(feature_range=(0, 1))
    dataset = scaler.fit_transform(dataset)

    # O artigo menciona um período de look-back, mas não o especifica. Uma escolha comum é 1 ano (12 meses).
    # Como os dados são anuais, um look-back de 1 ou 2 anos é mais apropriado.
    look_back = 2

    # Dividir em conjuntos de treino e teste (80% treino, 20% teste)
    train_size = int(len(dataset) * 0.8)
    train, test = dataset[0:train_size,:], dataset[train_size:len(dataset),:]

    trainX, trainY = create_dataset(train, look_back)
    testX, testY = create_dataset(test, look_back)

    # Reformatar entrada para [amostras, passos de tempo, características]
    trainX = np.reshape(trainX, (trainX.shape[0], 1, trainX.shape[1]))
    testX = np.reshape(testX, (testX.shape[0], 1, testX.shape[1]))

    # --- Arquitetura do Modelo baseada no artigo ---
    # O artigo menciona 128 unidades para camadas LSTM/GRU.
    
    # --- Modelo LSTM ---
    lstm_model = Sequential([
        LSTM(128, activation='relu', input_shape=(1, look_back)),
        Dense(1, activation='linear')
    ])
    lstm_model.compile(loss='mean_squared_error', optimizer='adam')
    lstm_model.fit(trainX, trainY, epochs=100, batch_size=1, verbose=0)

    # --- Modelo GRU ---
    gru_model = Sequential([
        GRU(128, activation='relu', input_shape=(1, look_back)),
        Dense(1, activation='linear')
    ])
    gru_model.compile(loss='mean_squared_error', optimizer='adam')
    gru_model.fit(trainX, trainY, epochs=100, batch_size=1, verbose=0)

    # --- Modelo Híbrido LSTM-GRU ---
    hybrid_model = Sequential([
        LSTM(128, activation='relu', return_sequences=True, input_shape=(1, look_back)),
        GRU(64, activation='relu'),
        Dense(1, activation='linear')
    ])
    hybrid_model.compile(loss='mean_squared_error', optimizer='adam')
    hybrid_model.fit(trainX, trainY, epochs=100, batch_size=1, verbose=0)

    # --- Avaliação ---
    models = {'LSTM': lstm_model, 'GRU': gru_model, 'Hybrid LSTM-GRU': hybrid_model}
    results = {}
    all_predictions = {}

    for name, model in models.items():
        # Previsões
        train_predict = model.predict(trainX)
        test_predict = model.predict(testX)

        # Transformação inversa das previsões
        train_predict = scaler.inverse_transform(train_predict)
        test_predict = scaler.inverse_transform(test_predict)
        
        # Transformação inversa dos valores reais
        train_actual = scaler.inverse_transform([trainY])
        test_actual = scaler.inverse_transform([testY])

        # Armazenar previsões para plotagem
        all_predictions[name] = test_predict

        # Calcular métricas
        rmse = np.sqrt(mean_squared_error(test_actual[0], test_predict[:,0]))
        mae = mean_absolute_error(test_actual[0], test_predict[:,0])
        mape = mean_absolute_percentage_error(test_actual[0], test_predict[:,0])
        results[name] = {'RMSE': rmse, 'MAE': mae, 'MAPE': mape}

    print(f"\n--- Results for {country_name} ---")
    for name, metrics in results.items():
        print(f"  Model: {name}")
        print(f"    RMSE: {metrics['RMSE']:.4f}")
        print(f"    MAE:  {metrics['MAE']:.4f}")
        print(f"    MAPE: {metrics['MAPE']:.4f}%")
    print("-" * 30)

    # --- Plotagem ---
    plt.figure(figsize=(12, 6))
    test_actual_plot = scaler.inverse_transform(test)
    plt.plot(unemployment_data.index[train_size+look_back:], test_actual_plot[look_back:], label='Actual Unemployment Rate', color='black', marker='o')
    
    colors = {'LSTM': 'blue', 'GRU': 'green', 'Hybrid LSTM-GRU': 'red'}
    for name, preds in all_predictions.items():
        plt.plot(unemployment_data.index[train_size+look_back:], preds, label=f'{name} Prediction', color=colors[name], linestyle='--')

    plt.title(f'Previsão de taxa de desemprego - {country_name}')
    plt.xlabel('Ano')
    plt.ylabel('Taxa de Desemprego (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{country_code}_forecasting_results.png')
    plt.show()


if __name__ == '__main__':
    # Países mencionados no artigo
    countries = {
        "United States": "USA",
        "United Kingdom": "GBR",
        "France": "FRA",
        "Turkey": "TUR",
        "Italy": "ITA",
        "Brazil": "BRA"
    }
    for name, code in countries.items():
        run_model_for_country(name, code)
