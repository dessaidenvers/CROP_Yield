
import pickle
import numpy as np


load_model = pickle.load(open('Crop_Yield_Model.sav', 'rb'))


test_data = (2,2,1,850.492719,23.978469,1,1,2,123)
Array_test_data = np.asarray(test_data)
reshaped_array = Array_test_data.reshape(1,-1)
prediction = load_model.predict(reshaped_array)
print('Crop yield = ',prediction)