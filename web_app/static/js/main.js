// Movie Recommendation System - JavaScript Functions

document.addEventListener('DOMContentLoaded', function() {
    // Initialize the application
    initializeApp();
});

function initializeApp() {
    // Add form validation
    const form = document.querySelector('form');
    if (form) {
        form.addEventListener('submit', handleFormSubmit);
    }
    
    // Add loading animation
    setupLoadingAnimation();
    
    // Add interactive elements
    setupInteractiveElements();
    
    // Add smooth scrolling
    setupSmoothScrolling();
}

function handleFormSubmit(event) {
    const form = event.target;
    const submitButton = form.querySelector('button[type="submit"]');
    
    // Validate form inputs
    if (!validateForm(form)) {
        event.preventDefault();
        return false;
    }
    
    // Show loading state
    if (submitButton) {
        submitButton.innerHTML = '<span class="loading"></span> Getting Recommendations...';
        submitButton.disabled = true;
    }
    
    // Add a small delay to show the loading animation
    setTimeout(() => {
        // Form will submit normally after validation
    }, 500);
}

function validateForm(form) {
    const userId = form.querySelector('#user_id');
    const nRecommendations = form.querySelector('#n_recommendations');
    
    let isValid = true;
    let errorMessage = '';
    
    // Validate User ID
    if (userId) {
        const userIdValue = parseInt(userId.value);
        if (isNaN(userIdValue) || userIdValue < 1 || userIdValue > 610) {
            errorMessage += 'Please enter a valid User ID (1-610).\n';
            userId.style.borderColor = '#e74c3c';
            isValid = false;
        } else {
            userId.style.borderColor = '#27ae60';
        }
    }
    
    // Validate Number of Recommendations
    if (nRecommendations) {
        const nRecsValue = parseInt(nRecommendations.value);
        if (isNaN(nRecsValue) || nRecsValue < 1 || nRecsValue > 20) {
            errorMessage += 'Please enter 1-20 recommendations.\n';
            nRecommendations.style.borderColor = '#e74c3c';
            isValid = false;
        } else {
            nRecommendations.style.borderColor = '#27ae60';
        }
    }
    
    if (!isValid) {
        alert(errorMessage);
    }
    
    return isValid;
}

function setupLoadingAnimation() {
    // Add CSS for loading animation if not already present
    const style = document.createElement('style');
    style.textContent = `
        .loading {
            display: inline-block;
            width: 16px;
            height: 16px;
            border: 2px solid rgba(255, 255, 255, 0.3);
            border-radius: 50%;
            border-top-color: #fff;
            animation: spin 1s ease-in-out infinite;
        }
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
    `;
    document.head.appendChild(style);
}

function setupInteractiveElements() {
    // Add hover effects to movie cards
    const movieCards = document.querySelectorAll('.movie-card');
    movieCards.forEach(card => {
        card.addEventListener('mouseenter', function() {
            this.style.transform = 'translateY(-3px)';
        });
        
        card.addEventListener('mouseleave', function() {
            this.style.transform = 'translateY(0)';
        });
    });
    
    // Add click-to-copy functionality for movie titles
    const movieTitles = document.querySelectorAll('.movie-title');
    movieTitles.forEach(title => {
        title.style.cursor = 'pointer';
        title.title = 'Click to copy movie title';
        
        title.addEventListener('click', function() {
            const text = this.textContent.replace('🎭', '').trim();
            copyToClipboard(text);
            showToast('Movie title copied to clipboard!');
        });
    });
}

function copyToClipboard(text) {
    if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text);
    } else {
        // Fallback for older browsers
        const textArea = document.createElement('textarea');
        textArea.value = text;
        textArea.style.position = 'fixed';
        textArea.style.left = '-999999px';
        textArea.style.top = '-999999px';
        document.body.appendChild(textArea);
        textArea.focus();
        textArea.select();
        document.execCommand('copy');
        textArea.remove();
    }
}

function showToast(message) {
    // Create toast notification
    const toast = document.createElement('div');
    toast.textContent = message;
    toast.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        background: #27ae60;
        color: white;
        padding: 12px 20px;
        border-radius: 5px;
        z-index: 1000;
        animation: slideIn 0.3s ease;
    `;
    
    // Add slide-in animation
    const style = document.createElement('style');
    style.textContent = `
        @keyframes slideIn {
            from { transform: translateX(100%); opacity: 0; }
            to { transform: translateX(0); opacity: 1; }
        }
    `;
    document.head.appendChild(style);
    
    document.body.appendChild(toast);
    
    // Remove toast after 3 seconds
    setTimeout(() => {
        toast.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => {
            if (toast.parentNode) {
                toast.parentNode.removeChild(toast);
            }
        }, 300);
    }, 3000);
}

function setupSmoothScrolling() {
    // Add smooth scrolling to anchor links
    const anchorLinks = document.querySelectorAll('a[href^="#"]');
    anchorLinks.forEach(link => {
        link.addEventListener('click', function(e) {
            e.preventDefault();
            const targetId = this.getAttribute('href');
            const targetElement = document.querySelector(targetId);
            
            if (targetElement) {
                targetElement.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });
}

// API functions for future enhancements
function getRecommendationsAPI(userId, method = 'hybrid', nRecs = 10) {
    const apiUrl = `/api/recommend/${userId}?method=${method}&n=${nRecs}`;
    
    return fetch(apiUrl)
        .then(response => response.json())
        .then(data => {
            if (data.error) {
                throw new Error(data.error);
            }
            return data.recommendations;
        })
        .catch(error => {
            console.error('Error fetching recommendations:', error);
            showToast('Error getting recommendations. Please try again.');
            return [];
        });
}

// Utility functions
function formatScore(score) {
    return parseFloat(score).toFixed(3);
}

function formatGenres(genres) {
    return genres.split('|').join(', ');
}

// Export functions for use in other scripts
window.MovieRecommendationApp = {
    getRecommendationsAPI,
    formatScore,
    formatGenres,
    showToast,
    copyToClipboard
};
