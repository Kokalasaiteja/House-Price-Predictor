# 🏠 Smart Property Valuer

**AI-Powered Real Estate Intelligence for Accurate House Price Predictions**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)

A sophisticated machine learning application that provides accurate house price estimates using advanced regression models with polynomial features and interaction terms.

## Live Preview
https://house-price-predictor-by-saiteja.streamlit.app/

## ✨ Features

- **🎯 Accurate Predictions**: Ridge Regression model with polynomial features for precise price estimates
- **🎨 Premium UI/UX**: Beautiful, responsive interface with glassmorphism design
- **📱 Mobile-Friendly**: Fully responsive design that works on all devices
- **🌙 Dark Mode Support**: Automatic theme switching based on user preferences
- **⚡ Real-time Processing**: Instant predictions with smooth animations
- **📊 Dataset Insights**: Built-in data visualization and model performance metrics

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Backend**: Python
- **ML Framework**: Scikit-learn
- **Data Processing**: Pandas, NumPy
- **Visualization**: Streamlit components
- **Styling**: Custom CSS with Poppins font

## 📋 Prerequisites

- Python 3.8 or higher
- pip package manager

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/smart-property-valuer.git
   cd smart-property-valuer
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser** and navigate to `http://localhost:8501`

## 📖 Usage

1. **Input Property Details**: Fill in the property specifications including:
   - Area (sq ft)
   - Number of bedrooms and bathrooms
   - Stories and parking spaces
   - Amenities (main road, guest room, basement, etc.)
   - Furnishing status

2. **Get Instant Estimate**: Click "Get Price Estimate" to receive an AI-powered price prediction

3. **View Results**: See your estimated property value with beautiful animations

## 📊 Dataset

The model is trained on the Housing dataset containing 545 property records with the following features:

- **Area**: Property area in square feet
- **Bedrooms**: Number of bedrooms
- **Bathrooms**: Number of bathrooms
- **Stories**: Number of stories
- **Main Road**: Proximity to main road (yes/no)
- **Guest Room**: Presence of guest room (yes/no)
- **Basement**: Basement availability (yes/no)
- **Hot Water Heating**: Hot water heating system (yes/no)
- **Air Conditioning**: AC availability (yes/no)
- **Parking**: Number of parking spaces
- **Preferred Area**: Location preference (yes/no)
- **Furnishing Status**: Furnishing level (unfurnished/semi-furnished/furnished)

## 🤖 Model Details

- **Algorithm**: Ridge Regression with L2 regularization
- **Feature Engineering**:
  - Polynomial features (degree 2)
  - Interaction terms (area × bedrooms, area × bathrooms)
- **Performance**: Optimized for accuracy and generalization
- **Training**: Cross-validated on the Housing dataset

## 🏗️ Project Structure

```
smart-property-valuer/
│
├── app.py                    # Main Streamlit application
├── house_price_prediction.py # Model training and utilities
├── ridge_model.pkl          # Trained Ridge Regression model
├── features.pkl             # Feature engineering pipeline
├── Housing.csv              # Training dataset
├── requirements.txt         # Python dependencies
├── .gitignore              # Git ignore rules
└── README.md               # Project documentation
```

## 🎨 UI Features

- **Glassmorphism Design**: Modern frosted glass effect
- **Gradient Backgrounds**: Beautiful color transitions
- **Smooth Animations**: CSS transitions and keyframes
- **Responsive Grid**: Adaptive layout for all screen sizes
- **Custom Typography**: Poppins font for premium feel
- **Interactive Elements**: Hover effects and focus states

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Dataset source: Housing dataset from Kaggle
- Icons: Emoji and custom SVG icons
- Fonts: Google Fonts (Poppins)
- Images: Unsplash for hero images

## 📞 Support

If you have any questions or issues, please open an issue on GitHub or contact the maintainers.

---

**Made with ❤️ using Streamlit and Scikit-learn**

