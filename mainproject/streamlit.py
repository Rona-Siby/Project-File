# import streamlit as st
# st.title('Smart Queue Frustration Predictor')
# st.subheader('Welcome to Smart Queue Frustration Predictor')
# # text=st.text_input('hh')
# # st.write('0')

# # waiting_time_min           float64
# # crowd_size                 float64
# # queue_speed                 object
# # time_of_day                 object
# # previous_bad_experience     object
# # service_type                object
# # frustration                 object
# # dtype: object


# wait=st.number_input('Waiting Time',min_value=0.0,max_value=55.8)
# st.write(wait)
# crowd=st.number_input('Crowd Size',min_value=1.0,max_value=59.0)
# st.write(crowd)
# speed=st.selectbox('Queue Speed',['Slow', 'Medium', 'Fast'])
# time=st.selectbox('Time of Day',['Afternoon','Morning','Evening'])
# exp=st.selectbox('Previous Expereince',['No','Yes'])
# service=st.selectbox('Service Type',['Bank','Government Office','Hospital','Metro'])














import streamlit as st
import pandas as pd
import joblib

st.title("🚶‍♂️💢 Smart Queue Frustration Predictor")
st.sidebar.image("5Ru7.gif")
# st.sidebar.image("sp.gif")

# Input boxes
wait = st.number_input("Waiting Time (minutes)", min_value=0.0, max_value=100.0)
crowd = st.number_input("Crowd Size", min_value=1, max_value=100)
speed = st.selectbox("Queue Speed", ["Slow", "Medium", "Fast"])
time = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening"])
exp = st.selectbox("Previous Bad Experience", ["Yes", "No"])
service = st.selectbox("Service Type", ["Bank", "Government Office", "Hospital", "Metro"])

st.markdown("""
    <style>
    div.stButton > button:first-child {
        background-color: #FF0000;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

if st.button("🔮 Predict"):
    user_input = {
        'waiting_time_min': wait,
        'crowd_size': crowd,
        'queue_speed': speed,
        'time_of_day': time,
        'previous_bad_experience': exp,
        'service_type': service
    }
    
    try:
        tree = joblib.load('model.pkl')
        model_columns = joblib.load('columns.pkl')
        
        input_df = pd.DataFrame([user_input])
        
        encoded = pd.get_dummies(
            input_df[['queue_speed', 'time_of_day', 'previous_bad_experience', 'service_type']],
            drop_first=True,
            dtype=int
        )
        
        encoded['waiting_time_min'] = wait
        encoded['crowd_size'] = crowd
        
        for col in model_columns:
            if col not in encoded.columns:
                encoded[col] = 0
        
        encoded = encoded[model_columns]
        
        prediction = tree.predict(encoded)
        result = prediction[0]
        
        if result == 0:
            st.error(f"## 🚨 FRUSTRATED")
        else:
            st.success(f"## 😊 CALM")
        
    except FileNotFoundError:
        st.error("❌ Model files not found! Run your ML code first.")