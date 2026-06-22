from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv1D, LSTM, Dropout

def build_model(input_shape):
    model = Sequential()

    model.add(Conv1D(128, 2, activation='relu', input_shape=input_shape))
    model.add(Dropout(0.3))

    model.add(LSTM(100))
    model.add(Dropout(0.3))

    model.add(Dense(64, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model