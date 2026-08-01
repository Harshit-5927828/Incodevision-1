import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Expanded Database of Uploaded Candidate Resumes
RESUMES_DATABASE = {
    "Candidate_01_Harshit": (
        "Experienced Python Data Scientist with 3 years of experience. Expert in Machine Learning, "
        "Natural Language Processing (NLP), Scikit-Learn, Pandas, TensorFlow, and building predictive models."
    ),
    "Candidate_02_Saumya": (
        "Full Stack Web Developer proficient in JavaScript, React.js, Node.js, Express, MongoDB, "
        "and MERN stack. Creative UI designer and familiar with cloud deployment via AWS."
    ),
    "Candidate_03_Abhishek": (
        "Data Analyst and AI Engineer with a strong background in SQL, Python programming, deep learning, "
        "data visualization tools like Tableau, and predictive analysis using neural networks."
    ),
    "Candidate_04_Devansh": (
        "Human Resources Manager with 5+ years handling recruitment, onboarding, talent acquisition, "
        "employee relations, corporate communication, and performance management software."
    ),
    "Candidate_05_Vikram": (
        "Machine Learning Engineer specialized in NLP applications. Proficient with Python, NLTK, Transformers, "
        "Scikit-Learn, data science workflows, model deployment, and cloud vector databases."
    ),
    "Candidate_06_Gunika": (
        "Cloud DevOps Engineer with extensive expertise in AWS, Docker, Kubernetes, CI/CD pipelines, "
        "Terraform, Jenkins, and Linux system administration. Focused on infrastructure automation."
    ),
    "Candidate_07_Vedanshi": (
        "Cybersecurity Specialist and Ethical Hacker. Skilled in penetration testing, network security, "
        "vulnerability assessments, SIEM tools, firewall configuration, and incident response operations."
    ),
    "Candidate_08_Rohit": (
        "Backend Developer specializing in Python, Django, FastAPI, PostgreSQL, and RESTful API architecture. "
        "Strong understanding of microservices, micro-architectures, and system scalability."
    ),
    "Candidate_09_Vivek": (
        "Frontend Engineer specialized in creating modern web applications. Expert in React.js, Redux, "
        "Tailwind CSS, TypeScript, HTML5, semantic markup, and cross-browser responsive UI design."
    ),
    "Candidate_10_Arjun": (
        "Data Engineer focused on big data frameworks. Deep experience with Apache Spark, Hadoop, Kafka, "
        "ETL pipeline construction, data warehousing in Snowflake, and complex SQL optimization."
    )
}

# 2. Expanded Target Job Descriptions
JOB_ROLES = {
    "1": {
        "title": "AI / Machine Learning Engineer",
        "description": "Looking for a Python Developer specialized in Machine Learning, NLP, Data Science, Scikit-Learn, and predictive model deployment."
    },
    "2": {
        "title": "Full Stack Developer (MERN)",
        "description": "Seeking a software engineer proficient in building web applications using React, Node.js, Express, MongoDB, and JavaScript frameworks."
    },
    "3": {
        "title": "Cloud DevOps Architect",
        "description": "Required a professional experienced in AWS cloud engineering, automated CI/CD pipelines, containerization using Docker, Kubernetes orchestration, and infrastructure as code with Terraform."
    },
    "4": {
        "title": "Cybersecurity Analyst",
        "description": "Looking for a security engineer expert in vulnerability assessments, ethical hacking, network defense mechanisms, penetration testing, and risk mitigation tools."
    }
}

def screen_resumes(job_desc):
    """Matches all database resumes against the chosen job description using NLP similarity."""
    names = list(RESUMES_DATABASE.keys())
    resumes = list(RESUMES_DATABASE.values())
    
    # Prepend the job description to the vectorization list at index 0
    corpus = [job_desc] + resumes
    
    # Transform text data to numerical features using TF-IDF mapping
    vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
    tfidf_matrix = vectorizer.fit_transform(corpus)
    
    # Calculate Cosine Similarity between the Job Description (index 0) and all Resumes (indices 1 to N)
    similarity_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    
    # Store results in a list of dictionaries
    results = []
    for i in range(len(names)):
        results.append({
            "Candidate": names[i],
            "Score": similarity_scores[i]
        })
        
    # Convert to a DataFrame and sort by match score descending
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values(by="Score", ascending=False).reset_index(drop=True)
    
    return df_results

def run_screener():
    print("=====================================================")
    print("         📋 AI RESUME SCREENING SYSTEM 📋            ")
    print("=====================================================")
    print("Select a target job description to screen candidates against:\n")
    
    for key, role in JOB_ROLES.items():
        print(f" [{key}] {role['title']}")
        print(f"     Requirement: {role['description']}\n")
        
    choice = input("Enter choice (1, 2, 3, or 4): ").strip()
    
    if choice not in JOB_ROLES:
        print("Invalid choice. Exiting system.")
        return
        
    selected_role = JOB_ROLES[choice]['title']
    selected_desc = JOB_ROLES[choice]['description']
    
    print(f"\nProcessing {len(RESUMES_DATABASE)} uploaded resumes for role: '{selected_role}'...")
    print("Analyzing keywords, semantic context, and computing similarity matrices...\n")
    
    # Perform screening and ranking
    ranking_table = screen_resumes(selected_desc)
    
    # Render the ranked results beautifully
    print("=====================================================")
    print(f"        🏆 RANKED CANDIDATE SCOREBOARD 🏆            ")
    print("=====================================================")
    
    for idx, row in ranking_table.iterrows():
        # Represent score as a matching accuracy percentage string
        percentage_score = row['Score'] * 100
        rank = idx + 1
        
        # Display matching highlights based on matching accuracy threshold boundaries
        if percentage_score > 35:
            status = "⭐ Highly Recommended"
        elif percentage_score >= 10:
            status = "⏹️ Reviewed / Potential Match"
        else:
            status = "❌ Low Match Requirement"
            
        print(f" Rank #{rank}: {row['Candidate']}")
        print(f"   ↳ Match Confidence: {percentage_score:.2f}% | Status: {status}\n")
        
    print("=====================================================")

if __name__ == "__main__":
    run_screener()