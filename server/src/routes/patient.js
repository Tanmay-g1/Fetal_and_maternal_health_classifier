import express from 'express';
import QuestionnaireResponse from '../models/QuestionnaireResponse.js';
import PatientProfile from '../models/PatientProfile.js';
import requireAuth from '../middleware/auth.js';

const router = express.Router();

router.use(requireAuth('patient'));

router.post('/questionnaire', async (req, res) => {
    const { answers } = req.body;
    try {
        // Here you would call your ML service and get a result
        const mlPrediction = { riskLabel: 'Low', riskScore: 0.15 }; // Dummy data

        const newResponse = new QuestionnaireResponse({
            patient: req.user.id,
            answers: answers,
            riskLabel: mlPrediction.riskLabel,
            riskScore: mlPrediction.riskScore
        });
        await newResponse.save();
        res.status(201).json({ message: "Questionnaire submitted", result: newResponse });
    } catch (error) {
        res.status(500).json({ error: 'Server error submitting questionnaire.' });
    }
});

// Maternal Health Assessment endpoint
router.post('/maternal-assessment', async (req, res) => {
    const { answers } = req.body;
    try {
        // Call your Python ML service
        const mlResult = await callMLService('maternal', Object.values(answers));
        
        // Save to database
        const newResponse = new QuestionnaireResponse({
            patient: req.user.id,
            answers: answers,
            riskLabel: mlResult.riskLabel, // Use 'riskLabel' from the ML service response
            assessmentType: 'maternal'
        });
        await newResponse.save();

        res.status(201).json({ 
            message: "Maternal health assessment completed", 
            result: { ...mlResult, prediction: mlResult.riskLabel } // Add prediction for compatibility
        });
    } catch (error) {
        console.error('Error:', error);
        res.status(500).json({ error: 'Failed to process maternal assessment.' });
    }
});

async function callMLService(modelType, answers) {
    try {
        const response = await fetch('http://localhost:5000/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model: modelType, data: answers })
        });
        const result = await response.json();
        return result;
    } catch (error) {
        console.error('ML Service Error:', error);
        throw new Error('ML service unavailable');
    }
}

// Get fetal health status for current patient
router.get('/fetal-status', async (req, res) => {
    try {
        const profile = await PatientProfile.findOne({ user: req.user.id })
            .populate('fetalHealthStatus.assessedBy', 'name');
        
        if (!profile || !profile.fetalHealthStatus || !profile.fetalHealthStatus.riskLevel) {
            return res.status(200).json({ 
                hasStatus: false, 
                message: 'No fetal health assessment found yet.' 
            });
        }
        
        const { riskLevel, riskLabel, assessedAt, assessedBy } = profile.fetalHealthStatus;
        
        // Generate 1-line message based on risk level
        const messages = {
            1: 'Your baby\'s health is normal. All indicators are within healthy ranges.',
            2: 'Your baby\'s health shows some concerning signs. Please consult your doctor for follow-up.',
            3: 'Your baby\'s health requires immediate attention. Please contact your doctor urgently.'
        };
        
        res.status(200).json({
            hasStatus: true,
            riskLevel,
            riskLabel,
            message: messages[riskLevel] || 'Assessment completed.',
            assessedAt,
            assessedBy: assessedBy ? assessedBy.name : 'Doctor'
        });
    } catch (error) {
        console.error('Error fetching fetal status:', error);
        res.status(500).json({ error: 'Failed to fetch fetal health status.' });
    }
});

export default router; // Use export default
