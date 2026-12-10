
import os
import re
import uuid
import logging
from pathlib import Path
from datetime import datetime

from flask import Flask, request, render_template_string
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from google import genai
from pypdf import PdfReader
from docx import Document

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# 1. APPLICATION CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "hirebot-secret")

UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

client = genai.Client(api_key=API_KEY) if API_KEY else None

logging.basicConfig(level=logging.INFO)


# =====================================================
# 2. ONE HUNDRED COMPANY JOB PROFILES
# =====================================================

JOBS = [
    {
        "company": "TCS",
        "role": "Python Developer",
        "description": "Develop Python applications, Flask, Django, REST APIs and backend services.",
        "skills": ["Python", "Flask", "Django", "SQL", "REST API", "Git"],
        "url": "https://www.tcs.com/careers"
    },
    {
        "company": "Infosys",
        "role": "Java Developer",
        "description": "Develop enterprise applications using Java, Spring Boot and databases.",
        "skills": ["Java", "Spring Boot", "Hibernate", "SQL", "Microservices"],
        "url": "https://career.infosys.com/"
    },
    {
        "company": "Wipro",
        "role": "Full Stack Developer",
        "description": "Build frontend and backend web applications.",
        "skills": ["HTML", "CSS", "JavaScript", "React", "Node.js"],
        "url": "https://careers.wipro.com/"
    },
    {
        "company": "HCLTech",
        "role": "Cloud Engineer",
        "description": "Manage cloud infrastructure and deployment systems.",
        "skills": ["AWS", "Azure", "Docker", "Kubernetes", "Linux"],
        "url": "https://www.hcltech.com/careers"
    },
    {
        "company": "Accenture",
        "role": "Data Analyst",
        "description": "Analyze datasets and create business dashboards.",
        "skills": ["Python", "SQL", "Excel", "Power BI", "Tableau"],
        "url": "https://www.accenture.com/in-en/careers"
    },
    {
        "company": "Cognizant",
        "role": "Software Engineer",
        "description": "Develop software applications and backend services.",
        "skills": ["Java", "Python", "SQL", "Git", "REST API"],
        "url": "https://careers.cognizant.com/"
    },
    {
        "company": "Capgemini",
        "role": "QA Automation Engineer",
        "description": "Perform software testing and automation.",
        "skills": ["Selenium", "Python", "Java", "Automation Testing", "API Testing"],
        "url": "https://www.capgemini.com/careers/"
    },
    {
        "company": "IBM",
        "role": "AI/ML Engineer",
        "description": "Build AI, machine learning and NLP applications.",
        "skills": ["Python", "Machine Learning", "Deep Learning", "TensorFlow", "NLP"],
        "url": "https://www.ibm.com/careers"
    },
    {
        "company": "Microsoft",
        "role": "Software Engineer",
        "description": "Develop scalable software and cloud applications.",
        "skills": ["Python", "Java", "C#", "DSA", "Azure"],
        "url": "https://careers.microsoft.com/"
    },
    {
        "company": "Google",
        "role": "Data Engineer",
        "description": "Develop data pipelines and large-scale data systems.",
        "skills": ["Python", "SQL", "BigQuery", "Spark", "Airflow"],
        "url": "https://www.google.com/about/careers/applications/"
    },
    {
        "company": "Amazon",
        "role": "Backend Developer",
        "description": "Develop scalable backend and distributed applications.",
        "skills": ["Java", "Python", "AWS", "SQL", "Microservices"],
        "url": "https://www.amazon.jobs/"
    },
    {
        "company": "Oracle",
        "role": "Database Developer",
        "description": "Design and manage enterprise databases.",
        "skills": ["SQL", "PL/SQL", "Oracle Database", "Python"],
        "url": "https://www.oracle.com/corporate/careers/"
    },
    {
        "company": "SAP",
        "role": "SAP Consultant",
        "description": "Work with ERP systems and enterprise applications.",
        "skills": ["SAP", "ERP", "SQL", "S/4HANA", "Excel"],
        "url": "https://jobs.sap.com/"
    },
    {
        "company": "Salesforce",
        "role": "Salesforce Developer",
        "description": "Develop CRM applications and Salesforce components.",
        "skills": ["Salesforce", "Apex", "JavaScript", "SOQL", "LWC"],
        "url": "https://careers.salesforce.com/"
    },
    {
        "company": "Deloitte",
        "role": "Business Analyst",
        "description": "Analyze business requirements and prepare reports.",
        "skills": ["Excel", "SQL", "Power BI", "Communication", "Agile"],
        "url": "https://www.deloitte.com/global/en/careers.html"
    },
    {
        "company": "Flipkart",
        "role": "Data Scientist",
        "description": "Build predictive models and analyze business datasets.",
        "skills": ["Python", "Machine Learning", "Statistics", "SQL", "Pandas"],
        "url": "https://www.flipkartcareers.com/"
    },
    {
        "company": "PhonePe",
        "role": "Backend Engineer",
        "description": "Build payment-related backend services.",
        "skills": ["Java", "Python", "Microservices", "SQL", "Kafka"],
        "url": "https://www.phonepe.com/careers/"
    },
    {
        "company": "Razorpay",
        "role": "Full Stack Engineer",
        "description": "Build web applications and payment integrations.",
        "skills": ["JavaScript", "React", "Node.js", "Python", "SQL"],
        "url": "https://razorpay.com/jobs/"
    },
    {
        "company": "Swiggy",
        "role": "Machine Learning Engineer",
        "description": "Build recommendation and prediction systems.",
        "skills": ["Python", "Machine Learning", "TensorFlow", "SQL", "Pandas"],
        "url": "https://careers.swiggy.com/"
    },
    {
        "company": "Bosch",
        "role": "Embedded Software Engineer",
        "description": "Develop embedded applications and real-time systems.",
        "skills": ["C", "C++", "Embedded C", "RTOS", "Linux"],
        "url": "https://www.bosch.com/careers/"
    }
]


# 80 additional company profiles (20 existing + 80 new = 100)
JOBS.extend([
    {
        'company': 'LTIMindtree',
        'role': 'Software Engineer',
        'description': 'Develop enterprise software and cloud-native applications.',
        'skills': ['Java', 'Python', 'SQL', 'Microservices', 'AWS'],
        'url': 'https://www.ltimindtree.com/careers/'
    },
    {
        'company': 'Tech Mahindra',
        'role': 'Software Developer',
        'description': 'Build digital platforms, enterprise applications and APIs.',
        'skills': ['Java', 'Python', 'JavaScript', 'SQL', 'REST API'],
        'url': 'https://www.techmahindra.com/careers/'
    },
    {
        'company': 'Mphasis',
        'role': 'Full Stack Developer',
        'description': 'Develop cloud and application services for enterprise clients.',
        'skills': ['JavaScript', 'React', 'Node.js', 'Java', 'SQL'],
        'url': 'https://careers.mphasis.com/'
    },
    {
        'company': 'Persistent Systems',
        'role': 'Software Engineer',
        'description': 'Create software products and digital engineering solutions.',
        'skills': ['Java', 'Python', 'C++', 'SQL', 'Git'],
        'url': 'https://www.persistent.com/careers/'
    },
    {
        'company': 'UST',
        'role': 'Python Developer',
        'description': 'Develop software solutions and backend services.',
        'skills': ['Python', 'Flask', 'SQL', 'REST API', 'Git'],
        'url': 'https://www.ust.com/en/careers'
    },
    {
        'company': 'Zensar Technologies',
        'role': 'QA Engineer',
        'description': 'Test enterprise applications and automate quality processes.',
        'skills': ['Selenium', 'Java', 'Python', 'API Testing', 'Automation Testing'],
        'url': 'https://www.zensar.com/careers'
    },
    {
        'company': 'Birlasoft',
        'role': 'Data Engineer',
        'description': 'Build data integration and analytics solutions.',
        'skills': ['Python', 'SQL', 'Spark', 'Airflow', 'AWS'],
        'url': 'https://www.birlasoft.com/careers'
    },
    {
        'company': 'Hexaware Technologies',
        'role': 'Java Developer',
        'description': 'Develop scalable enterprise applications.',
        'skills': ['Java', 'Spring Boot', 'SQL', 'Hibernate', 'REST API'],
        'url': 'https://hexaware.com/careers/'
    },
    {
        'company': 'Coforge',
        'role': 'Cloud Engineer',
        'description': 'Build and maintain cloud infrastructure and services.',
        'skills': ['AWS', 'Azure', 'Docker', 'Kubernetes', 'Linux'],
        'url': 'https://www.coforge.com/careers'
    },
    {
        'company': 'L&T Technology Services',
        'role': 'Embedded Software Engineer',
        'description': 'Develop embedded and engineering software systems.',
        'skills': ['C', 'C++', 'Embedded C', 'RTOS', 'Linux'],
        'url': 'https://www.ltts.com/careers'
    },
    {
        'company': 'KPIT Technologies',
        'role': 'Automotive Software Engineer',
        'description': 'Develop automotive software and connected vehicle systems.',
        'skills': ['C++', 'Python', 'Embedded C', 'Linux', 'RTOS'],
        'url': 'https://www.kpit.com/careers/'
    },
    {
        'company': 'Tata Elxsi',
        'role': 'Software Engineer',
        'description': 'Develop software for automotive, media and healthcare domains.',
        'skills': ['C++', 'Python', 'Java', 'Linux', 'Git'],
        'url': 'https://www.tataelxsi.com/careers'
    },
    {
        'company': 'Myntra',
        'role': 'Backend Engineer',
        'description': 'Build e-commerce services and scalable backend systems.',
        'skills': ['Java', 'Python', 'SQL', 'Microservices', 'Kafka'],
        'url': 'https://careers.myntra.com/'
    },
    {
        'company': 'Meesho',
        'role': 'Software Development Engineer',
        'description': 'Develop scalable commerce and logistics applications.',
        'skills': ['Java', 'Python', 'DSA', 'SQL', 'Microservices'],
        'url': 'https://www.meesho.io/jobs'
    },
    {
        'company': 'Zomato',
        'role': 'Backend Developer',
        'description': 'Build food delivery and platform services.',
        'skills': ['Java', 'Python', 'SQL', 'REST API', 'Microservices'],
        'url': 'https://www.zomato.com/careers'
    },
    {
        'company': 'Ola',
        'role': 'Software Engineer',
        'description': 'Develop mobility, marketplace and connected technology solutions.',
        'skills': ['Java', 'Python', 'C++', 'SQL', 'AWS'],
        'url': 'https://www.olacabs.com/careers'
    },
    {
        'company': 'Uber',
        'role': 'Software Engineer',
        'description': 'Build distributed applications and mobility platforms.',
        'skills': ['Java', 'Python', 'Go', 'SQL', 'DSA'],
        'url': 'https://www.uber.com/careers/'
    },
    {
        'company': 'Paytm',
        'role': 'Backend Engineer',
        'description': 'Develop digital payment and financial technology services.',
        'skills': ['Java', 'Python', 'Microservices', 'SQL', 'Kafka'],
        'url': 'https://paytm.com/careers/'
    },
    {
        'company': 'Groww',
        'role': 'Software Engineer',
        'description': 'Build investment and financial technology applications.',
        'skills': ['Java', 'Python', 'JavaScript', 'SQL', 'REST API'],
        'url': 'https://groww.in/careers'
    },
    {
        'company': 'CRED',
        'role': 'Backend Engineer',
        'description': 'Develop secure financial product services.',
        'skills': ['Java', 'Kotlin', 'Python', 'Microservices', 'SQL'],
        'url': 'https://careers.cred.club/'
    },
    {
        'company': 'MakeMyTrip',
        'role': 'Full Stack Developer',
        'description': 'Build travel booking and customer-facing applications.',
        'skills': ['JavaScript', 'React', 'Node.js', 'Java', 'SQL'],
        'url': 'https://www.makemytrip.com/careers/'
    },
    {
        'company': 'NVIDIA',
        'role': 'AI Software Engineer',
        'description': 'Develop accelerated computing and AI software.',
        'skills': ['C++', 'Python', 'CUDA', 'Deep Learning', 'Linux'],
        'url': 'https://www.nvidia.com/en-us/about-nvidia/careers/'
    },
    {
        'company': 'Intel',
        'role': 'Hardware Software Engineer',
        'description': 'Develop processor, platform and systems software.',
        'skills': ['C', 'C++', 'Python', 'Linux', 'Embedded C'],
        'url': 'https://jobs.intel.com/'
    },
    {
        'company': 'Qualcomm',
        'role': 'Embedded Software Engineer',
        'description': 'Develop wireless, mobile and embedded software.',
        'skills': ['C', 'C++', 'Embedded C', 'Linux', 'RTOS'],
        'url': 'https://www.qualcomm.com/company/careers'
    },
    {
        'company': 'AMD',
        'role': 'Software Engineer',
        'description': 'Develop processor, graphics and system software.',
        'skills': ['C++', 'Python', 'Linux', 'Git', 'Computer Architecture'],
        'url': 'https://www.amd.com/en/corporate/careers'
    },
    {
        'company': 'Cisco',
        'role': 'Network Software Engineer',
        'description': 'Develop networking, security and cloud software.',
        'skills': ['Python', 'Java', 'Linux', 'Networking', 'REST API'],
        'url': 'https://jobs.cisco.com/'
    },
    {
        'company': 'Adobe',
        'role': 'Software Development Engineer',
        'description': 'Build creative cloud and digital experience products.',
        'skills': ['Java', 'C++', 'Python', 'JavaScript', 'DSA'],
        'url': 'https://careers.adobe.com/'
    },
    {
        'company': 'Apple',
        'role': 'Software Engineer',
        'description': 'Develop software for consumer devices and services.',
        'skills': ['Swift', 'Python', 'C++', 'Java', 'DSA'],
        'url': 'https://jobs.apple.com/'
    },
    {
        'company': 'Netflix',
        'role': 'Software Engineer',
        'description': 'Build streaming platform and distributed services.',
        'skills': ['Java', 'Python', 'Go', 'Microservices', 'SQL'],
        'url': 'https://jobs.netflix.com/'
    },
    {
        'company': 'Meta',
        'role': 'Software Engineer',
        'description': 'Develop social platforms and large-scale applications.',
        'skills': ['Python', 'JavaScript', 'React', 'C++', 'DSA'],
        'url': 'https://www.metacareers.com/'
    },
    {
        'company': 'PayPal',
        'role': 'Software Engineer',
        'description': 'Develop secure online payment and commerce systems.',
        'skills': ['Java', 'Python', 'Microservices', 'SQL', 'REST API'],
        'url': 'https://www.paypal.com/us/webapps/mpp/jobs'
    },
    {
        'company': 'Intuit',
        'role': 'Software Engineer',
        'description': 'Build financial software and customer-focused applications.',
        'skills': ['Java', 'Python', 'JavaScript', 'SQL', 'AWS'],
        'url': 'https://careers.intuit.com/'
    },
    {
        'company': 'JPMorgan Chase',
        'role': 'Software Engineer',
        'description': 'Develop banking, data and financial technology systems.',
        'skills': ['Java', 'Python', 'SQL', 'Spring Boot', 'Microservices'],
        'url': 'https://careers.jpmorgan.com/'
    },
    {
        'company': 'Goldman Sachs',
        'role': 'Technology Analyst',
        'description': 'Develop financial technology and data platforms.',
        'skills': ['Java', 'Python', 'SQL', 'C++', 'Data Structures'],
        'url': 'https://www.goldmansachs.com/careers'
    },
    {
        'company': 'Morgan Stanley',
        'role': 'Technology Associate',
        'description': 'Build enterprise systems and financial applications.',
        'skills': ['Java', 'Python', 'SQL', 'JavaScript', 'Agile'],
        'url': 'https://www.morganstanley.com/people-opportunities'
    },
    {
        'company': 'American Express',
        'role': 'Software Engineer',
        'description': 'Develop payment, risk and customer service applications.',
        'skills': ['Java', 'Python', 'SQL', 'REST API', 'AWS'],
        'url': 'https://www.americanexpress.com/en-us/careers/'
    },
    {
        'company': 'Walmart Global Tech',
        'role': 'Software Engineer',
        'description': 'Build retail technology, supply chain and e-commerce systems.',
        'skills': ['Java', 'Python', 'SQL', 'Microservices', 'Cloud'],
        'url': 'https://careers.walmart.com/'
    },
    {
        'company': 'Target',
        'role': 'Software Engineer',
        'description': 'Develop retail platforms and data-driven applications.',
        'skills': ['Java', 'Python', 'JavaScript', 'SQL', 'Cloud'],
        'url': 'https://corporate.target.com/careers'
    },
    {
        'company': 'Paychex',
        'role': 'Software Developer',
        'description': 'Develop payroll, HR and business software.',
        'skills': ['Java', 'C#', 'SQL', 'JavaScript', 'REST API'],
        'url': 'https://www.paychex.com/careers'
    },
    {
        'company': 'Siemens',
        'role': 'Software Engineer',
        'description': 'Develop industrial automation and digital engineering software.',
        'skills': ['C++', 'Python', 'Java', 'Linux', 'IoT'],
        'url': 'https://jobs.siemens.com/'
    },
    {
        'company': 'GE Vernova',
        'role': 'Software Engineer',
        'description': 'Build software for energy systems and industrial applications.',
        'skills': ['Python', 'Java', 'C++', 'Data Analysis', 'Cloud'],
        'url': 'https://careers.gevernova.com/'
    },
    {
        'company': 'Honeywell',
        'role': 'Automation Software Engineer',
        'description': 'Develop automation, control and embedded systems.',
        'skills': ['C', 'C++', 'Python', 'Embedded C', 'RTOS'],
        'url': 'https://careers.honeywell.com/'
    },
    {
        'company': 'Schneider Electric',
        'role': 'Software Engineer',
        'description': 'Build energy management and industrial automation software.',
        'skills': ['Python', 'Java', 'IoT', 'SQL', 'Cloud'],
        'url': 'https://www.se.com/ww/en/about-us/careers/'
    },
    {
        'company': 'ABB',
        'role': 'Embedded Software Engineer',
        'description': 'Develop robotics, automation and industrial control software.',
        'skills': ['C++', 'C', 'Python', 'Linux', 'Embedded C'],
        'url': 'https://careers.abb/'
    },
    {
        'company': 'Continental',
        'role': 'Automotive Software Engineer',
        'description': 'Develop automotive electronics and vehicle software.',
        'skills': ['C', 'C++', 'Embedded C', 'AUTOSAR', 'RTOS'],
        'url': 'https://www.continental.com/en/career/'
    },
    {
        'company': 'Mercedes-Benz Research and Development India',
        'role': 'Software Engineer',
        'description': 'Develop connected vehicle and automotive software solutions.',
        'skills': ['C++', 'Python', 'Java', 'Linux', 'Machine Learning'],
        'url': 'https://www.mercedes-benz.com/en/careers/'
    },
    {
        'company': 'Toyota Connected',
        'role': 'Software Engineer',
        'description': 'Build connected mobility and vehicle data platforms.',
        'skills': ['Java', 'Python', 'Cloud', 'SQL', 'REST API'],
        'url': 'https://www.toyotaconnected.com/careers'
    },
    {
        'company': 'Volvo Group',
        'role': 'Software Engineer',
        'description': 'Develop software for connected transport and industrial systems.',
        'skills': ['C++', 'Python', 'Embedded C', 'Linux', 'Cloud'],
        'url': 'https://www.volvogroup.com/en/careers.html'
    },
    {
        'company': 'Jio Platforms',
        'role': 'Software Developer',
        'description': 'Build telecom, digital and cloud-based applications.',
        'skills': ['Java', 'Python', 'JavaScript', 'SQL', 'Microservices'],
        'url': 'https://careers.jio.com/'
    },
    {
        'company': 'Airtel',
        'role': 'Software Engineer',
        'description': 'Develop telecom platforms, APIs and digital services.',
        'skills': ['Java', 'Python', 'SQL', 'Cloud', 'REST API'],
        'url': 'https://www.airtel.in/careers/'
    },
    {
        'company': 'Ericsson',
        'role': 'Network Software Engineer',
        'description': 'Develop telecom network and cloud-native software.',
        'skills': ['Java', 'Python', 'C++', 'Linux', 'Networking'],
        'url': 'https://www.ericsson.com/en/careers'
    },
    {
        'company': 'Nokia',
        'role': 'Software Engineer',
        'description': 'Build networking, telecom and embedded software.',
        'skills': ['C++', 'Python', 'Java', 'Linux', 'Networking'],
        'url': 'https://www.nokia.com/about-us/careers/'
    },
    {
        'company': 'Red Hat',
        'role': 'Software Engineer',
        'description': 'Develop open-source enterprise and cloud software.',
        'skills': ['Python', 'Linux', 'Kubernetes', 'Go', 'Git'],
        'url': 'https://www.redhat.com/en/jobs'
    },
    {
        'company': 'VMware by Broadcom',
        'role': 'Cloud Engineer',
        'description': 'Develop virtualization and cloud infrastructure solutions.',
        'skills': ['Java', 'Python', 'Linux', 'Kubernetes', 'Docker'],
        'url': 'https://careers.broadcom.com/'
    },
    {
        'company': 'Atlassian',
        'role': 'Software Engineer',
        'description': 'Build collaboration and developer productivity products.',
        'skills': ['Java', 'Python', 'JavaScript', 'React', 'SQL'],
        'url': 'https://www.atlassian.com/company/careers'
    },
    {
        'company': 'Twilio',
        'role': 'Software Engineer',
        'description': 'Develop communication APIs and cloud services.',
        'skills': ['Python', 'Java', 'Node.js', 'REST API', 'AWS'],
        'url': 'https://www.twilio.com/en-us/company/jobs'
    },
    {
        'company': 'ServiceNow',
        'role': 'Software Developer',
        'description': 'Build workflow automation and enterprise cloud applications.',
        'skills': ['JavaScript', 'Java', 'Python', 'SQL', 'REST API'],
        'url': 'https://careers.servicenow.com/'
    },
    {
        'company': 'Workday',
        'role': 'Software Engineer',
        'description': 'Develop enterprise finance and human resources software.',
        'skills': ['Java', 'Python', 'SQL', 'Cloud', 'REST API'],
        'url': 'https://workday.wd5.myworkdayjobs.com/Workday'
    },
    {
        'company': 'Booking.com',
        'role': 'Software Engineer',
        'description': 'Build travel technology and large-scale web services.',
        'skills': ['Java', 'Python', 'JavaScript', 'SQL', 'Microservices'],
        'url': 'https://careers.booking.com/'
    },
    {
        'company': 'Airbnb',
        'role': 'Software Engineer',
        'description': 'Develop marketplace, search and booking applications.',
        'skills': ['Python', 'Java', 'JavaScript', 'React', 'SQL'],
        'url': 'https://careers.airbnb.com/'
    },
    {
        'company': 'LinkedIn',
        'role': 'Software Engineer',
        'description': 'Build professional networking and data-driven products.',
        'skills': ['Java', 'Python', 'Scala', 'SQL', 'Machine Learning'],
        'url': 'https://careers.linkedin.com/'
    },
    {
        'company': 'Spotify',
        'role': 'Backend Engineer',
        'description': 'Develop music streaming and personalization services.',
        'skills': ['Python', 'Java', 'JavaScript', 'Machine Learning', 'Cloud'],
        'url': 'https://www.lifeatspotify.com/jobs'
    },
    {
        'company': 'Dropbox',
        'role': 'Software Engineer',
        'description': 'Build cloud storage and collaboration applications.',
        'skills': ['Python', 'Go', 'JavaScript', 'React', 'SQL'],
        'url': 'https://jobs.dropbox.com/'
    },
    {
        'company': 'GitHub',
        'role': 'Software Engineer',
        'description': 'Develop developer collaboration and code hosting tools.',
        'skills': ['Ruby', 'JavaScript', 'Go', 'Python', 'Git'],
        'url': 'https://www.github.careers/'
    },
    {
        'company': 'Canonical',
        'role': 'Software Engineer',
        'description': 'Develop Linux, cloud and open-source software.',
        'skills': ['Python', 'Go', 'Linux', 'C', 'Kubernetes'],
        'url': 'https://canonical.com/careers'
    },
    {
        'company': 'Arm',
        'role': 'Software Engineer',
        'description': 'Develop processor architecture tools and embedded software.',
        'skills': ['C', 'C++', 'Python', 'Embedded C', 'Linux'],
        'url': 'https://careers.arm.com/'
    },
    {
        'company': 'Synopsys',
        'role': 'Software Engineer',
        'description': 'Develop semiconductor design and verification tools.',
        'skills': ['C++', 'Python', 'Tcl', 'Linux', 'Algorithms'],
        'url': 'https://www.synopsys.com/careers.html'
    },
    {
        'company': 'Cadence',
        'role': 'Software Engineer',
        'description': 'Build electronic design automation software.',
        'skills': ['C++', 'Python', 'Java', 'Linux', 'Algorithms'],
        'url': 'https://www.cadence.com/en_US/home/company/careers.html'
    },
    {
        'company': 'Ansys',
        'role': 'Software Developer',
        'description': 'Develop engineering simulation and analysis software.',
        'skills': ['C++', 'Python', 'Java', 'Numerical Methods', 'Linux'],
        'url': 'https://www.ansys.com/careers'
    },
    {
        'company': 'Autodesk',
        'role': 'Software Engineer',
        'description': 'Build design, engineering and 3D software products.',
        'skills': ['C++', 'Python', 'JavaScript', 'C#', 'Cloud'],
        'url': 'https://www.autodesk.com/careers'
    },
    {
        'company': 'Unity',
        'role': 'Software Engineer',
        'description': 'Develop real-time 3D, game engine and developer tools.',
        'skills': ['C++', 'C#', 'Python', 'Unity Engine', 'Graphics'],
        'url': 'https://careers.unity.com/'
    },
    {
        'company': 'Epic Games',
        'role': 'Software Engineer',
        'description': 'Develop game engine and interactive software.',
        'skills': ['C++', 'Python', 'C#', 'Graphics', 'Algorithms'],
        'url': 'https://www.epicgames.com/site/en-US/careers'
    },
    {
        'company': 'Electronic Arts',
        'role': 'Game Software Engineer',
        'description': 'Develop game systems and interactive experiences.',
        'skills': ['C++', 'C#', 'Python', 'Java', 'Algorithms'],
        'url': 'https://www.ea.com/careers'
    },
    {
        'company': 'Riot Games',
        'role': 'Software Engineer',
        'description': 'Build online game services and player-facing systems.',
        'skills': ['C++', 'Python', 'Java', 'SQL', 'Networking'],
        'url': 'https://www.riotgames.com/en/work-with-us'
    },
    {
        'company': "BYJU'S",
        'role': 'Software Developer',
        'description': 'Develop learning platforms and education technology applications.',
        'skills': ['JavaScript', 'React', 'Node.js', 'Python', 'SQL'],
        'url': 'https://byjus.com/careers/'
    },
    {
        'company': 'Freshworks',
        'role': 'Software Engineer',
        'description': 'Build customer engagement and business software products.',
        'skills': ['Java', 'Ruby', 'JavaScript', 'React', 'SQL'],
        'url': 'https://www.freshworks.com/company/careers/'
    },
    {
        'company': 'Zoho',
        'role': 'Software Developer',
        'description': 'Develop business applications and cloud-based products.',
        'skills': ['Java', 'C++', 'Python', 'JavaScript', 'SQL'],
        'url': 'https://www.zoho.com/careers.html'
    },
    {
        'company': 'Chargebee',
        'role': 'Software Engineer',
        'description': 'Build subscription billing and revenue management software.',
        'skills': ['Java', 'Python', 'JavaScript', 'SQL', 'REST API'],
        'url': 'https://www.chargebee.com/careers/'
    },
    {
        'company': 'Postman',
        'role': 'Software Engineer',
        'description': 'Develop API collaboration and developer tooling products.',
        'skills': ['JavaScript', 'Node.js', 'Python', 'REST API', 'React'],
        'url': 'https://www.postman.com/company/careers/'
    },
    {
        'company': 'BrowserStack',
        'role': 'Software Engineer',
        'description': 'Build cloud testing infrastructure and developer tools.',
        'skills': ['Java', 'JavaScript', 'Python', 'Selenium', 'AWS'],
        'url': 'https://www.browserstack.com/careers'
    },
])


# =====================================================
# 3. SKILL DATABASE
# =====================================================

SKILLS = [
    "Python", "Java", "JavaScript", "C++", "C#", "C",
    "HTML", "CSS", "React", "Node.js",
    "Flask", "Django", "SQL", "MySQL",
    "MongoDB", "PostgreSQL",
    "AWS", "Azure", "Docker", "Kubernetes",
    "Linux", "Git",
    "Machine Learning", "Deep Learning",
    "NLP", "TensorFlow", "PyTorch",
    "Pandas", "NumPy", "Scikit-learn",
    "Power BI", "Tableau", "Excel",
    "Data Analysis", "Data Science",
    "Spring Boot", "Hibernate",
    "Microservices", "REST API",
    "Selenium", "Automation Testing", "API Testing",
    "Statistics", "Spark", "Airflow", "BigQuery",
    "Salesforce", "Apex", "SOQL", "LWC",
    "SAP", "ERP", "S/4HANA",
    "PL/SQL", "Oracle Database",
    "Communication", "Agile", "DSA",
    "Kafka", "Embedded C", "RTOS"
]


# =====================================================
# 4. FILE VALIDATION
# =====================================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ["pdf", "docx", "txt"]
    )


# =====================================================
# 5. RESUME PARSING
# =====================================================

def extract_resume_text(filepath):

    extension = Path(filepath).suffix.lower()

    if extension == ".pdf":

        reader = PdfReader(filepath)

        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    elif extension == ".docx":

        document = Document(filepath)

        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

    elif extension == ".txt":

        text = Path(filepath).read_text(
            encoding="utf-8",
            errors="replace"
        )

    else:
        raise ValueError("Unsupported resume format.")

    if len(text.strip()) < 30:
        raise ValueError(
            "Resume text could not be extracted. "
            "Please upload a text-based PDF or DOCX."
        )

    return text


# =====================================================
# 6. NLP SKILL EXTRACTION
# =====================================================

def extract_skills(text):

    detected = []

    text = text.lower()

    for skill in SKILLS:

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(skill.lower())
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, text):

            detected.append(skill)

    return detected


# =====================================================
# 7. RESUME AND COMPANY MATCHING
# =====================================================

def calculate_match(resume_text, resume_skills, job):

    job_text = (
        job["role"] + " "
        + job["description"] + " "
        + " ".join(job["skills"])
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    matrix = vectorizer.fit_transform(
        [resume_text, job_text]
    )

    similarity = cosine_similarity(
        matrix[0:1],
        matrix[1:2]
    )[0][0] * 100

    resume_skill_set = {
        skill.lower() for skill in resume_skills
    }

    matched = [
        skill for skill in job["skills"]
        if skill.lower() in resume_skill_set
    ]

    missing = [
        skill for skill in job["skills"]
        if skill.lower() not in resume_skill_set
    ]

    skill_score = (
        len(matched) / len(job["skills"])
    ) * 100

    final_score = (
        similarity * 0.35
        + skill_score * 0.65
    )

    return {
        **job,
        "score": round(final_score, 2),
        "matched": matched,
        "missing": missing,
        "skill_score": round(skill_score, 2)
    }


def analyze_jobs(resume_text):

    skills = extract_skills(resume_text)

    results = []

    for job in JOBS:

        result = calculate_match(
            resume_text,
            skills,
            job
        )

        results.append(result)

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return skills, results


# =====================================================
# 8. GEMINI AI ANALYSIS
# =====================================================

def generate_ai_report(resume_text, skills, results):

    if client is None:

        return (
            "Gemini API key is missing. "
            "Add your API key in the .env file. "
            "Company matching is still available."
        )

    top_jobs = results[:5]

    job_details = ""

    for job in top_jobs:

        job_details += f"""
Company: {job['company']}
Role: {job['role']}
Match percentage: {job['score']}%
Required skills: {', '.join(job['skills'])}
Skills in resume: {', '.join(job['matched'])}
Missing skills: {', '.join(job['missing'])}
Description: {job['description']}

"""

    prompt = f"""
You are HireBot, an AI recruitment assistant.

Analyze the candidate resume carefully.

CANDIDATE RESUME:
{resume_text[:12000]}

DETECTED SKILLS:
{', '.join(skills)}

TOP COMPANY MATCHES:
{job_details}

Generate a professional report containing:

1. Candidate skill summary.
2. Best suitable company.
3. Best suitable job role.
4. Why this company matches the resume.
5. Skills the company expects.
6. Skills the candidate already possesses.
7. Missing skills the candidate should learn.
8. Suggestions to improve the resume.
9. Five preliminary interview questions.
10. Recommended preparation roadmap.
11. Steps to apply through the company's careers website.

Use only information supported by the resume.
Do not invent qualifications or experience.
Do not claim a job vacancy is currently available.
These are sample job profiles, not live vacancies.
Match percentages are approximate and not hiring decisions.
"""

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    return response.text or "No AI report generated."


# =====================================================
# 9. HOME PAGE
# =====================================================

HOME_HTML = """
<!DOCTYPE html>
<html>
<head>
<title>HireBot AI Recruitment</title>

<meta name="viewport"
content="width=device-width, initial-scale=1">

<style>
body {
    font-family: Arial;
    background: #eef2ff;
    padding: 25px;
}
.container {
    max-width: 750px;
    margin: 40px auto;
    padding: 35px;
    background: white;
    border-radius: 15px;
    box-shadow: 0 5px 20px #0002;
}
h1 { color: #273c75; }
input {
    display: block;
    margin: 20px 0;
}
button {
    background: #273c75;
    color: white;
    padding: 13px 25px;
    border: none;
    border-radius: 7px;
    cursor: pointer;
}
</style>
</head>

<body>

<div class="container">

<h1>HireBot</h1>

<h3>AI-Powered Recruitment Chatbot</h3>

<p>
Upload your resume to discover suitable companies,
required skills and job opportunities.
</p>

<form action="/analyze"
method="POST"
enctype="multipart/form-data">

<label>Upload your resume:</label>

<input type="file"
name="resume"
accept=".pdf,.docx,.txt"
required>

<button type="submit">
Analyze My Resume
</button>

</form>

<h3>HireBot Features</h3>

<ul>
<li>Resume Parsing</li>
<li>NLP Skill Extraction</li>
<li>100 Company Job Profiles</li>
<li>Company Skill Requirements</li>
<li>Missing Skill Identification</li>
<li>AI Resume Analysis</li>
<li>Interview Questions</li>
<li>Company Recommendation</li>
<li>Suitability Report</li>
</ul>

</div>
</body>
</html>
"""


# =====================================================
# 10. COMPLETE CANDIDATE REPORT
# =====================================================

REPORT_HTML = """
<!DOCTYPE html>
<html>
<head>

<title>HireBot Candidate Report</title>

<meta name="viewport"
content="width=device-width, initial-scale=1">

<style>

body {
    font-family: Arial;
    background: #eef2ff;
    padding: 20px;
}

.container {
    max-width: 1100px;
    margin: auto;
    background: white;
    padding: 30px;
    border-radius: 15px;
}

h1, h2, h3 {
    color: #273c75;
}

.card {
    background: #f7f8fc;
    padding: 22px;
    margin: 20px 0;
    border-radius: 10px;
}

.skill {
    display: inline-block;
    background: #d9f8e5;
    color: #17633a;
    padding: 8px;
    margin: 4px;
    border-radius: 6px;
}

.missing {
    display: inline-block;
    background: #ffe2d6;
    color: #a33a20;
    padding: 8px;
    margin: 4px;
    border-radius: 6px;
}

.required {
    display: inline-block;
    background: #dce8ff;
    color: #244da0;
    padding: 8px;
    margin: 4px;
    border-radius: 6px;
}

.score {
    font-size: 28px;
    font-weight: bold;
    color: green;
}

.apply {
    display: inline-block;
    background: #273c75;
    color: white;
    padding: 12px 18px;
    border-radius: 7px;
    text-decoration: none;
    margin-top: 10px;
}

.ai {
    white-space: pre-wrap;
    line-height: 1.7;
}

button {
    padding: 12px 20px;
    background: #273c75;
    color: white;
    border: none;
    border-radius: 7px;
    cursor: pointer;
}

@media(max-width:600px) {
    .container { padding: 15px; }
}

@media print {
    body { background: white; }
    .apply, button, .back { display: none; }
}

</style>

</head>

<body>

<div class="container">

<h1>HireBot Candidate Suitability Report</h1>

<p>
Analysis date: {{ date }}
</p>

<div class="card">

<h2>Your Resume Skills</h2>

{% for skill in skills %}

<span class="skill">{{ skill }}</span>

{% endfor %}

{% if not skills %}
<p>No known skills were detected in this resume.</p>
{% endif %}

</div>


<div class="card">

<h2>Best Suitable Company</h2>

<h3>{{ best.company }}</h3>

<h3>{{ best.role }}</h3>

<div class="score">
{{ best.score }}% Match
</div>

<p><b>Skills required by this company:</b></p>

{% for skill in best.skills %}
<span class="required">{{ skill }}</span>
{% endfor %}

<p><b>Skills found in your resume:</b></p>

{% for skill in best.matched %}
<span class="skill">{{ skill }}</span>
{% endfor %}

{% if not best.matched %}
<p>No matching skills detected.</p>
{% endif %}

<p><b>Skills you need to learn:</b></p>

{% for skill in best.missing %}
<span class="missing">{{ skill }}</span>
{% endfor %}

<p><b>Job description:</b></p>

<p>{{ best.description }}</p>

<a class="apply"
href="{{ best.url }}"
target="_blank"
rel="noopener noreferrer">

Visit {{ best.company }} Careers / Apply

</a>

<p>
This link opens the official careers portal.
Check for an active vacancy before applying.
</p>

</div>


<h2>All 100 Company Skill Requirements</h2>

<p>
Green = skills found in your resume.
Blue = skills required by the company.
Red = skills not detected in your resume.
</p>

{% for job in results %}

<div class="card">

<h2>{{ job.company }}</h2>

<h3>{{ job.role }}</h3>

<div class="score">
{{ job.score }}% Match
</div>

<p><b>Job description:</b></p>

<p>{{ job.description }}</p>

<p><b>Skills this company is looking for:</b></p>

{% for skill in job.skills %}
<span class="required">{{ skill }}</span>
{% endfor %}

<p><b>Your matching skills:</b></p>

{% for skill in job.matched %}
<span class="skill">{{ skill }}</span>
{% endfor %}

{% if not job.matched %}
<p>No matching skills detected.</p>
{% endif %}

<p><b>Skills you need to improve:</b></p>

{% for skill in job.missing %}
<span class="missing">{{ skill }}</span>
{% endfor %}

<p>
<b>Skill coverage:</b>
{{ job.skill_score }}%
</p>

<a class="apply"
href="{{ job.url }}"
target="_blank"
rel="noopener noreferrer">

Visit {{ job.company }} Careers / Apply

</a>

</div>

{% endfor %}


<div class="card">

<h2>Gemini AI Analysis</h2>

<div class="ai">{{ ai_report }}</div>

</div>


<button onclick="window.print()">
Download / Print Report
</button>

<br><br>

<a class="back" href="/">
Analyze Another Resume
</a>

</div>
</body>
</html>
"""


# =====================================================
# 11. FLASK ROUTES
# =====================================================

@app.route("/")
def home():

    return render_template_string(HOME_HTML)


@app.route("/health")
def health():

    return {
        "status": "running",
        "gemini_connected": client is not None,
        "companies": len(JOBS)
    }


@app.route("/test-ai")
def test_ai():

    if client is None:
        return "Gemini API key missing in .env", 500

    try:

        response = client.models.generate_content(
            model=MODEL,
            contents="Say Hello HireBot!"
        )

        return response.text or "No response from Gemini."

    except Exception:

        app.logger.exception("Gemini test failed")

        return (
            "Gemini API test failed. Check your API key, "
            "model name and API availability. See terminal.",
            500
        )


@app.route("/analyze", methods=["POST"])
def analyze():

    saved_file = None

    try:

        if "resume" not in request.files:
            return "Please upload a resume.", 400

        file = request.files["resume"]

        if not file.filename:
            return "No file selected.", 400

        if not allowed_file(file.filename):
            return "Upload PDF, DOCX or TXT only.", 400

        filename = secure_filename(file.filename)

        saved_file = UPLOAD_FOLDER / (
            uuid.uuid4().hex + "_" + filename
        )

        file.save(saved_file)

        # Extract resume
        resume_text = extract_resume_text(saved_file)

        # Extract skills and match companies
        skills, results = analyze_jobs(resume_text)

        # Select best company
        best = results[0]

        # Generate Gemini AI report
        try:

            ai_report = generate_ai_report(
                resume_text,
                skills,
                results
            )

        except Exception:

            app.logger.exception("Gemini analysis failed")

            ai_report = (
                "Gemini AI analysis could not be completed. "
                "Please check the API key, model name and API availability. "
                "Your automatic company and skill matching results "
                "are still available."
            )

        return render_template_string(
            REPORT_HTML,
            date=datetime.now().strftime("%d-%m-%Y %H:%M"),
            skills=skills,
            results=results,
            best=best,
            ai_report=ai_report
        )

    except Exception:

        app.logger.exception("Resume analysis failed")

        return (
            "Resume analysis failed. Check the VS Code terminal "
            "for the exact error and try another PDF or DOCX file.",
            400
        )

    finally:

        # Remove temporary resume after analysis
        if saved_file and saved_file.exists():

            try:
                saved_file.unlink()
            except OSError:
                app.logger.warning("Could not delete temporary resume")


@app.errorhandler(413)
def file_too_large(error):

    return "Resume file is too large. Maximum size is 10 MB.", 413


# =====================================================
# 12. START APPLICATION
# =====================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
