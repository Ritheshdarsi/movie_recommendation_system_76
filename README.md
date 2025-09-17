 
# 🎬 CineAI - AI-Powered Movie Recommendation System

A sophisticated movie recommendation web application powered by hybrid machine learning algorithms, featuring multi-language support and modern UI design.

## ✨ Features

- **🧠 Hybrid AI Engine**: Combines collaborative filtering and content-based recommendations
- **🌍 Multi-Language Support**: Hindi, Tamil, Telugu, Malayalam, Kannada, Marathi, and English
- **🎭 Genre-Based Filtering**: Intelligent genre matching and preferences
- **📱 Responsive Design**: Modern, Netflix-inspired UI with glassmorphism effects
- **⚡ Real-time Recommendations**: Fast, personalized movie suggestions
- **🎨 Interactive Interface**: Smooth animations and user-friendly design

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
git clone https://github.com/your-username/movie-recommendation-system.git
cd movie-recommendation-system

text

2. **Create virtual environment**
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate

text

3. **Install dependencies**
pip install -r requirements.txt

text

4. **Run the application**
cd web_app
python app.py

text

5. **Open your browser**
Navigate to `http://localhost:5000`

## 🏗️ Project Structure

movie_recommendation_system/
│
├── web_app/
│ ├── app.py # Main Flask application
│ ├── templates/
│ │ ├── index.html # Home page
│ │ ├── recommendations.html # Results page
│ │ └── error.html # Error page
│ └── static/
│ └── images/
│
├── data/
│ └── raw/ # MovieLens dataset (optional)
│
├── requirements.txt # Python dependencies
├── README.md # Project documentation
└── .gitignore # Git ignore rules

text

## 🎯 How It Works

1. **Data Processing**: Loads MovieLens dataset or creates dummy data with Indian movies
2. **Model Training**: Trains hybrid recommender using NMF and content-based filtering
3. **User Interface**: Modern web interface for selecting preferences
4. **Recommendation Engine**: Generates personalized movie suggestions
5. **Results Display**: Shows recommendations with ratings, genres, and metadata

## 🛠️ Technology Stack

- **Backend**: Python, Flask
- **Machine Learning**: scikit-learn, pandas, NumPy
- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap 5
- **UI/UX**: Glassmorphism design, Font Awesome icons
- **Data**: MovieLens dataset support

## 📊 Machine Learning Models

- **Collaborative Filtering**: Non-negative Matrix Factorization (NMF)
- **Content-Based**: TF-IDF vectorization with cosine similarity
- **Hybrid Approach**: Combines both methods for better accuracy

## 🌐 Supported Languages

- 🇮🇳 Hindi (हिंदी)
- 🇮🇳 Tamil (தமிழ்)
- 🇮🇳 Telugu (తెలుగు)
- 🇮🇳 Malayalam (മലയാളം)
- 🇮🇳 Kannada (ಕನ್ನಡ)
- 🇮🇳 Marathi (मराठी)
- 🇺🇸 English

## 🎬 Sample Movies Database

The system includes 60+ movies from various Indian and international cinema:
- Bollywood classics and modern hits
- South Indian cinema (Tamil, Telugu, Malayalam, Kannada)
- Regional cinema (Marathi)
- Hollywood blockbusters

## 🔧 Configuration

### Adding Your Own Dataset
1. Place CSV files in `data/raw/` directory:
   - `movies.csv` (movieId, title, genres)
   - `ratings.csv` (userId, movieId, rating, timestamp)
   - Optional: `tags.csv`, `links.csv`

### Customizing Recommendations
- Modify `SimpleHybridRecommender` class in `app.py`
- Adjust genre patterns in `INDIAN_LANGUAGE_PATTERNS`
- Update movie database in `create_indian_movies_dataset()`

## 📸 Screenshots

### Home Page
Modern, intuitive interface for selecting preferences

### Recommendations Page
Beautifully designed movie cards with ratings and metadata

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- MovieLens dataset by GroupLens Research
- Bootstrap and Font Awesome for UI components
- Flask community for excellent documentation
- scikit-learn for machine learning tools

## 🐛 Known Issues

- Requires local dataset or uses dummy data
- Limited to predefined user profiles in dummy mode
- Poster images not included (uses placeholder icons)

## 🔮 Future Enhancements

- [ ] Real movie poster integration
- [ ] User authentication and profiles
- [ ] Movie ratings and reviews
- [ ] Social features and sharing
- [ ] Advanced filtering options
- [ ] API for mobile apps

## 📧 Contact

Your Name - [your.email@example.com](mailto:your.email@example.com)

Project Link: [https://github.com/your-username/movie-recommendation-system](https://github.com/your-username/movie-recommendation-system)

---

⭐ **Star this repo if you found it helpful!**