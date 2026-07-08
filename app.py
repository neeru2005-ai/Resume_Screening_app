import streamlit as st
import pickle
import nltk
import re

from nltk import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download('wordnet')
nltk.download('omw-1.4')
from nltk.corpus import stopwords
nltk.download('stopwords')
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('punkt_tab')
nltk.download('stopwords')

#loading model
svc=pickle.load(open('model.pkl','rb'))
tf1=pickle.load(open('tf.pkl','rb'))

def cleanResume(text):
  cleanTxt=re.sub(r'http\S+|www\S+|https\S+|@\S+|#\S+',' ',text)#remove #,http,@
  cleanTxt=re.sub(r'[^\w\s]','',cleanTxt)#for punctuation(specific symbol)
  cleanTxt=re.sub(r'\d+','',cleanTxt)#for numbers
  cleanTxt=re.sub(r'\s+',' ',cleanTxt)#for  extra space
  cleanTxt=cleanTxt.lower()#for lower case
  cleanTxt=re.sub(r'[\r\n\t]','',cleanTxt)#new line
  #remove special char
  #/s whitespace,/w letters,digit and underscore,^ means not

  return cleanTxt


#web app
st.title("Resume Screening App")

def main():
    upload_file=st.file_uploader('Upload your resume',type=['txt'])

    if upload_file is not None:
        try:
            resume_bytes=upload_file.read()
            resume_text=resume_bytes.decode("utf-8")

        except UnicodeDecodeError:
            #if utf-8 decoding fails ,try decoding with 'latin-1'
            resume_text=resume_bytes.decode("latin-1")

        #resume_bytes = upload_file.read()
        #resume_text = resume_bytes.decode("utf-8")

        cleaned_resume=cleanResume(resume_text)

        t=word_tokenize(cleaned_resume)
        stop_words = set(stopwords.words("english"))
        t = [word for word in t if word not in stop_words]
        #t=[word for word in t if word not in stopwords]

        lemmatizer = WordNetLemmatizer()
        t=[lemmatizer.lemmatize(word) for word in t]
        cleaned_resume=" ".join(t)



        input_data=tf1.transform([cleaned_resume])
        #st.write(input_data.nnz)

        prediction_id=svc.predict(input_data)[0]
        #st.write("Prediction ID:", prediction_id)



        category_mapping = {6: 'Data Science', 12: 'HR', 0: 'Advocate', 1: 'Arts', 24: 'Web Designing',
                            16: 'Mechanical Engineer', 22: 'Sales', 14: 'Health and fitness', 5: 'Civil Engineer',
                            15: 'Java Developer', 4: 'Business Analyst', 21: 'SAP Developer',
                            2: 'Automation Testing', 11: 'Electrical Engineering', 18: 'Operations Manager',
                            20: 'Python Developer', 8: 'DevOps Engineer',
                            17: 'Network Security Engineer', 19: 'PMO', 7: 'Database', 13: 'Headoop',
                            10: 'ETL Developer', 9: 'DotNet Developer', 3: 'Blockchain',
                            23: 'Testing'
                            }
        predicted_category = category_mapping[prediction_id]
        st.write(predicted_category)

if __name__=='__main__':
    main()

