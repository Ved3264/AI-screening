import { useState, useEffect, useRef, useCallback } from 'react'
import axios from 'axios'
import Webcam from 'react-webcam'
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision'
import botIcon from './assets/simple_bot.png'

const API_URL = 'http://localhost:8000'

function App() {
  const [questions, setQuestions] = useState([])
  const [currentIndex, setCurrentIndex] = useState(0)
  const [answers, setAnswers] = useState([])
  const [currentAnswer, setCurrentAnswer] = useState('')
  const [isRecording, setIsRecording] = useState(false)
  const [recognition, setRecognition] = useState(null)
  const [loading, setLoading] = useState(true)
  const [submitting, setSubmitting] = useState(false)
  const [result, setResult] = useState(null)
  const [timer, setTimer] = useState(60)
  const [isSpeaking, setIsSpeaking] = useState(false)
  const [hasStarted, setHasStarted] = useState(false)
  const [permissionDenied, setPermissionDenied] = useState(false)

  // Eye Tracking State
  const webcamRef = useRef(null)
  const [faceLandmarker, setFaceLandmarker] = useState(null)
  const [distractionScore, setDistractionScore] = useState(10)
  const [isDistracted, setIsDistracted] = useState(false)
  const lastVideoTime = useRef(-1)
  const requestRef = useRef(null)
  const distractionStartTime = useRef(null)

  useEffect(() => {
    fetchQuestions()
    setupSpeechRecognition()
    loadFaceLandmarker()
  }, [])

  const loadFaceLandmarker = async () => {
    try {
      const filesetResolver = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
      )
      const landmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
        baseOptions: {
          modelAssetPath: `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
          delegate: "GPU"
        },
        outputFaceBlendshapes: true,
        runningMode: "VIDEO",
        numFaces: 1
      })
      setFaceLandmarker(landmarker)
    } catch (error) {
      console.error("Error loading FaceLandmarker:", error)
    }
  }

  const fetchQuestions = async () => {
    try {
      const response = await axios.get(`${API_URL}/questions`)
      setQuestions(response.data)
      setLoading(false)
    } catch (error) {
      console.error('Error fetching questions:', error)
      setLoading(false)
    }
  }

  const setupSpeechRecognition = () => {
    if ('webkitSpeechRecognition' in window || 'SpeechRecognition' in window) {
      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition
      const recognitionInstance = new SpeechRecognition()
      recognitionInstance.continuous = true
      recognitionInstance.interimResults = true

      recognitionInstance.onresult = (event) => {
        let finalTranscript = ''
        for (let i = event.resultIndex; i < event.results.length; ++i) {
          if (event.results[i].isFinal) {
            finalTranscript += event.results[i][0].transcript
          }
        }
        if (finalTranscript) {
          setCurrentAnswer(prev => prev + ' ' + finalTranscript)
        }
      }

      recognitionInstance.onerror = (event) => {
        if (event.error === 'not-allowed') {
          setPermissionDenied(true)
          setIsRecording(false)
        }
      }

      recognitionInstance.onend = () => {
        if (hasStarted && !submitting && !result && !isSpeaking) {
          setTimeout(() => {
            try {
              recognitionInstance.start()
            } catch (e) { /* ignore */ }
          }, 100)
        } else {
          setIsRecording(false)
        }
      }

      setRecognition(recognitionInstance)
    }
  }

  const startListening = () => {
    if (recognition && !isRecording) {
      try {
        recognition.start()
        setIsRecording(true)
        setPermissionDenied(false)
      } catch (error) {
        // ignore
      }
    }
  }

  const stopListening = () => {
    if (recognition) {
      recognition.stop()
      setIsRecording(false)
    }
  }

  const canvasRef = useRef(null)

  // Eye Tracking Loop
  const predictWebcam = useCallback(() => {
    if (faceLandmarker && webcamRef.current && webcamRef.current.video) {
      const video = webcamRef.current.video
      if (video.readyState === 4) {
        if (video.currentTime !== lastVideoTime.current) {
          lastVideoTime.current = video.currentTime
          const startTimeMs = performance.now()

          try {
            const results = faceLandmarker.detectForVideo(video, startTimeMs)

            // Draw on canvas
            const canvas = canvasRef.current
            if (canvas) {
              const ctx = canvas.getContext('2d')
              canvas.width = video.videoWidth
              canvas.height = video.videoHeight
              ctx.clearRect(0, 0, canvas.width, canvas.height)

              if (results.faceLandmarks && results.faceLandmarks.length > 0) {
                const landmarks = results.faceLandmarks[0]

                // Draw rectangles around eyes
                // Left Eye indices (approx): 33, 133
                // Right Eye indices (approx): 362, 263

                const drawEyeBox = (indices) => {
                  let minX = 1, minY = 1, maxX = 0, maxY = 0
                  indices.forEach(idx => {
                    const x = landmarks[idx].x
                    const y = landmarks[idx].y
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                  })

                  // Add padding
                  const padding = 0.02
                  minX -= padding
                  maxX += padding
                  minY -= padding
                  maxY += padding

                  // Mirror coordinates because webcam is mirrored
                  const width = canvas.width
                  const height = canvas.height

                  // Since mirrored: x becomes (1-x)
                  const startX = (1 - maxX) * width
                  const startY = minY * height
                  const w = (maxX - minX) * width
                  const h = (maxY - minY) * height

                  ctx.strokeStyle = '#00ff00'
                  ctx.lineWidth = 2
                  ctx.strokeRect(startX, startY, w, h)
                }

                // Simple bounding box indices for eyes
                const leftEyeIndices = [33, 133, 160, 158, 153, 144]
                const rightEyeIndices = [362, 263, 385, 387, 373, 380]

                drawEyeBox(leftEyeIndices)
                drawEyeBox(rightEyeIndices)

                const blendshapes = results.faceBlendshapes[0].categories
                const threshold = 0.5
                const lookLeft = blendshapes.find(b => b.categoryName === 'eyeLookOutRight')?.score || 0
                const lookRight = blendshapes.find(b => b.categoryName === 'eyeLookOutLeft')?.score || 0
                const lookUp = blendshapes.find(b => b.categoryName === 'eyeLookUpLeft')?.score || 0
                const lookDown = blendshapes.find(b => b.categoryName === 'eyeLookDownLeft')?.score || 0

                if (lookLeft > threshold || lookRight > threshold || lookUp > threshold || lookDown > threshold) {
                  handleDistraction(true)
                  ctx.strokeStyle = 'red'
                  ctx.strokeRect(0, 0, canvas.width, canvas.height) // Red border on whole screen if distracted
                } else {
                  handleDistraction(false)
                }
              } else {
                handleDistraction(true)
              }
            }
          } catch (e) {
            console.error("Tracking error:", e)
          }
        }
      }
    }
    requestRef.current = requestAnimationFrame(predictWebcam)
  }, [faceLandmarker])

  const handleDistraction = (distracted) => {
    if (distracted) {
      if (!distractionStartTime.current) {
        distractionStartTime.current = Date.now()
      } else {
        const duration = Date.now() - distractionStartTime.current
        if (duration > 2000) { // 2 seconds tolerance
          setIsDistracted(true)
          // Penalize score only once per distraction event (debounced effectively by state)
          // We'll just decrement slowly if they keep looking away
          if (Math.random() > 0.9) { // Random sampling to avoid rapid decrement
            setDistractionScore(prev => Math.max(0, prev - 1))
          }
        }
      }
    } else {
      distractionStartTime.current = null
      setIsDistracted(false)
    }
  }

  useEffect(() => {
    if (hasStarted) {
      requestRef.current = requestAnimationFrame(predictWebcam)
    }
    return () => cancelAnimationFrame(requestRef.current)
  }, [hasStarted, predictWebcam])


  // Question Flow Logic
  useEffect(() => {
    if (hasStarted && questions.length > 0 && questions[currentIndex]) {
      // Stop recording/timer when new question starts (AI speaks first)
      stopListening()
      setTimer(60)
      setCurrentAnswer('')

      // Speak
      speakText(questions[currentIndex].text)
    }
    return () => {
      window.speechSynthesis.cancel()
      setIsSpeaking(false)
    }
  }, [currentIndex, questions, hasStarted])

  // Timer & Recording Start Logic (After AI finishes speaking)
  useEffect(() => {
    if (hasStarted && !isSpeaking && !submitting && !result) {
      // AI finished speaking, start timer and recording
      startListening()

      const interval = setInterval(() => {
        setTimer((prev) => {
          if (prev <= 1) {
            handleNext()
            return 60
          }
          return prev - 1
        })
      }, 1000)
      return () => clearInterval(interval)
    }
  }, [isSpeaking, hasStarted, submitting, result])

  const speakText = (text) => {
    window.speechSynthesis.cancel()
    const utterance = new SpeechSynthesisUtterance(text)

    const play = () => {
      const voices = window.speechSynthesis.getVoices()
      const preferredVoice = voices.find(v => v.name.includes('Google US English')) ||
        voices.find(v => v.name.includes('Zira')) ||
        voices.find(v => v.lang.startsWith('en'))

      if (preferredVoice) {
        utterance.voice = preferredVoice
      }

      utterance.rate = 1
      utterance.pitch = 1

      utterance.onstart = () => setIsSpeaking(true)
      utterance.onend = () => setIsSpeaking(false)

      window.speechSynthesis.speak(utterance)
    }

    if (window.speechSynthesis.getVoices().length === 0) {
      window.speechSynthesis.addEventListener('voiceschanged', play, { once: true })
    } else {
      play()
    }
  }

  const handleNext = () => {
    window.speechSynthesis.cancel()
    setIsSpeaking(false)
    stopListening()

    const newAnswers = [...answers, { question_id: questions[currentIndex].id, answer_text: currentAnswer }]
    setAnswers(newAnswers)

    if (currentIndex < questions.length - 1) {
      setCurrentIndex(currentIndex + 1)
    } else {
      submitAnswers(newAnswers)
    }
  }

  const submitAnswers = async (finalAnswers) => {
    setSubmitting(true)
    stopListening()

    try {
      const response = await axios.post(`${API_URL}/submit`, {
        answers: finalAnswers,
        distraction_score: distractionScore
      })
      setResult(response.data)
    } catch (error) {
      console.error('Error submitting answers:', error)
      alert('Failed to submit answers. Please check the backend connection.')
    } finally {
      setSubmitting(false)
    }
  }

  const [micAllowed, setMicAllowed] = useState(false)
  const [cameraAllowed, setCameraAllowed] = useState(false)

  const checkMic = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      setMicAllowed(true)
      // Stop the stream immediately, we just wanted to check permission
      stream.getTracks().forEach(track => track.stop())
    } catch (err) {
      console.error("Mic permission denied:", err)
      setMicAllowed(false)
      alert("Microphone access is required. Please allow access in your browser settings.")
    }
  }

  const checkCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true })
      setCameraAllowed(true)
      stream.getTracks().forEach(track => track.stop())
    } catch (err) {
      console.error("Camera permission denied:", err)
      setCameraAllowed(false)
      alert("Camera access is required. Please allow access in your browser settings.")
    }
  }

  if (loading) return <div className="container"><h1>Loading...</h1></div>

  if (!hasStarted) {
    return (
      <div className="container">
        <h1>AI Screening Interview</h1>
        <div className="card" style={{ textAlign: 'center' }}>
          <div style={{
            width: '120px',
            height: '120px',
            margin: '0 auto 2rem',
            borderRadius: '50%',
            overflow: 'hidden',
            border: '2px solid var(--border)'
          }}>
            <img src={botIcon} alt="Bot" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
          </div>
          <h2 style={{ marginBottom: '1rem', color: 'var(--text)' }}>Welcome</h2>
          <p style={{ color: 'var(--text-secondary)', marginBottom: '2rem' }}>
            To begin, we need to verify your devices.
          </p>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem', alignItems: 'center', marginBottom: '2rem' }}>

            {/* Camera Check */}
            <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
              <div style={{
                width: '20px', height: '20px', borderRadius: '50%',
                backgroundColor: cameraAllowed ? 'var(--success)' : '#e2e8f0'
              }}></div>
              <span>Camera</span>
              {!cameraAllowed && (
                <button
                  onClick={checkCamera}
                  style={{ padding: '0.25rem 0.75rem', fontSize: '0.9rem' }}
                >
                  Enable Camera
                </button>
              )}
            </div>

            {/* Mic Check */}
            <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
              <div style={{
                width: '20px', height: '20px', borderRadius: '50%',
                backgroundColor: micAllowed ? 'var(--success)' : '#e2e8f0'
              }}></div>
              <span>Microphone</span>
              {!micAllowed && (
                <button
                  onClick={checkMic}
                  style={{ padding: '0.25rem 0.75rem', fontSize: '0.9rem' }}
                >
                  Enable Mic
                </button>
              )}
            </div>

          </div>

          <button
            onClick={() => setHasStarted(true)}
            disabled={!micAllowed || !cameraAllowed}
            style={{
              fontSize: '1.2rem',
              padding: '1rem 2rem',
              opacity: (!micAllowed || !cameraAllowed) ? 0.5 : 1,
              cursor: (!micAllowed || !cameraAllowed) ? 'not-allowed' : 'pointer'
            }}
          >
            Start Interview
          </button>
        </div>
      </div>
    )
  }

  if (result) {
    return (
      <div className="container">
        <h1>Interview Results</h1>
        <div className="card">
          <div style={{ textAlign: 'center', marginBottom: '2rem' }}>
            <h2 style={{ fontSize: '3rem', color: 'var(--primary)', margin: 0 }}>{result.total_score}/10</h2>
            <p style={{ color: 'var(--text-secondary)' }}>Overall Score</p>
            <p style={{ fontSize: '0.9rem', color: distractionScore < 7 ? 'var(--error)' : 'var(--success)' }}>
              Focus Score: {distractionScore}/10
            </p>
          </div>

          <div style={{ marginBottom: '2rem' }}>
            <h3>Overall Feedback</h3>
            <p className="feedback-text">{result.overall_feedback}</p>
          </div>

          <h3>Category Breakdown</h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem', marginTop: '1rem' }}>
            {result.categories.map((cat, idx) => (
              <div key={idx}>
                <div className="category-score">
                  <span>{cat.category}</span>
                  <span>{cat.score}/10</span>
                </div>
                <div className="score-bar-bg">
                  <div className="score-bar-fill" style={{ width: `${cat.score * 10}%` }}></div>
                </div>
                <p className="feedback-text">{cat.feedback}</p>
              </div>
            ))}
          </div>

          <button onClick={() => window.location.reload()} style={{ marginTop: '2rem', width: '100%' }}>
            Start New Interview
          </button>
        </div>
      </div>
    )
  }

  if (submitting) {
    return (
      <div className="container">
        <h1>Analyzing Responses...</h1>
        <div className="card" style={{ textAlign: 'center' }}>
          <p>Our AI is reviewing your answers. This may take a moment.</p>
        </div>
      </div>
    )
  }

  if (questions.length === 0) return <div className="container"><h1>No questions found.</h1></div>

  const currentQuestion = questions[currentIndex]
  const progress = ((currentIndex + 1) / questions.length) * 100

  return (
    <div className="container">
      <h1>AI Screening Interview</h1>

      {/* Distraction Alert */}
      {isDistracted && (
        <div style={{
          position: 'fixed',
          top: '20px',
          left: '50%',
          transform: 'translateX(-50%)',
          backgroundColor: '#ef4444',
          color: 'white',
          padding: '1rem 2rem',
          borderRadius: '0.5rem',
          zIndex: 1000,
          fontWeight: 'bold',
          boxShadow: '0 4px 6px rgba(0,0,0,0.1)'
        }}>
          ⚠️ Please look at the screen!
        </div>
      )}

      {/* Webcam Monitor - Fixed Top Right */}
      <div style={{
        position: 'fixed',
        top: '20px',
        right: '20px',
        width: '240px',
        height: '180px',
        borderRadius: '0.5rem',
        overflow: 'hidden',
        border: '2px solid var(--border)',
        backgroundColor: 'black',
        zIndex: 100,
        boxShadow: '0 4px 6px rgba(0,0,0,0.1)'
      }}>
        <Webcam
          ref={webcamRef}
          style={{ width: '100%', height: '100%', objectFit: 'cover', position: 'absolute', top: 0, left: 0 }}
          width={320}
          height={240}
          mirrored
          onUserMedia={() => setCameraAllowed(true)}
          onUserMediaError={(err) => {
            console.error("Webcam error:", err)
            setCameraAllowed(false)
          }}
        />
        <canvas
          ref={canvasRef}
          style={{ width: '100%', height: '100%', position: 'absolute', top: 0, left: 0 }}
        />
        <div style={{
          position: 'absolute',
          top: 0,
          left: 0,
          backgroundColor: 'rgba(0,0,0,0.6)',
          color: 'white',
          padding: '2px 6px',
          fontSize: '0.7rem',
          zIndex: 60,
          borderBottomRightRadius: '4px',
          pointerEvents: 'none'
        }}>
          Eye Monitor
        </div>
      </div>

      <div className="card" style={{ position: 'relative' }}>
        <div className="progress-bar">
          <div className="progress-fill" style={{ width: `${progress}%` }}></div>
        </div>

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
          <h2 style={{ color: 'var(--text-secondary)', fontSize: '1rem', margin: 0 }}>
            Question {currentIndex + 1} / {questions.length}
          </h2>
          <div style={{
            fontWeight: 'bold',
            color: timer < 10 ? 'var(--error)' : 'var(--primary)',
            fontSize: '1.2rem'
          }}>
            {timer}s
          </div>
        </div>

        {/* Avatar Section */}
        <div style={{
          display: 'flex',
          justifyContent: 'center',
          marginBottom: '1.5rem',
          marginTop: '1rem'
        }}>
          <div style={{
            width: '100px',
            height: '100px',
            borderRadius: '50%',
            overflow: 'hidden',
            border: '2px solid var(--border)',
            opacity: isSpeaking ? 1 : 0.8,
            transition: 'opacity 0.2s ease',
            boxShadow: isSpeaking ? '0 0 15px var(--primary)' : 'none'
          }}>
            <img
              src={botIcon}
              alt="AI Bot"
              style={{ width: '100%', height: '100%', objectFit: 'cover' }}
            />
          </div>
        </div>

        <h3 style={{ fontSize: '1.25rem', marginBottom: '1.5rem', textAlign: 'center', color: 'var(--text)' }}>
          {currentQuestion.text}
          <div style={{ marginTop: '0.5rem' }}>
            <button
              onClick={() => speakText(currentQuestion.text)}
              style={{
                padding: '0.25rem 0.75rem',
                fontSize: '0.8rem',
                backgroundColor: 'white',
                border: '1px solid var(--border)',
                color: 'var(--text-secondary)',
                borderRadius: '0.25rem',
                boxShadow: 'none'
              }}
            >
              🔊 Replay
            </button>
          </div>
        </h3>

        <div style={{
          padding: '1.5rem',
          backgroundColor: '#f8fafc',
          borderRadius: '0.25rem',
          marginBottom: '1.5rem',
          textAlign: 'center',
          minHeight: '80px',
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'center',
          alignItems: 'center',
          border: isRecording ? '1px solid var(--primary)' : '1px solid var(--border)'
        }}>
          {currentAnswer ? (
            <p style={{ fontStyle: 'italic', color: 'var(--text)', fontSize: '1.1rem' }}>"{currentAnswer}"</p>
          ) : (
            <p style={{ color: 'var(--text-secondary)' }}>
              {isSpeaking ? "AI is speaking..." : (isRecording ? "Listening..." : "Preparing...")}
            </p>
          )}
        </div>

        {permissionDenied && (
          <div style={{
            padding: '1rem',
            backgroundColor: '#fee2e2',
            color: '#ef4444',
            borderRadius: '0.25rem',
            marginBottom: '1rem',
            textAlign: 'center'
          }}>
            Microphone access denied. Please enable permissions and <button onClick={() => window.location.reload()} style={{ padding: '0.25rem 0.5rem', fontSize: '0.9rem', marginLeft: '0.5rem' }}>Refresh</button>
          </div>
        )}

        <div style={{ display: 'flex', justifyContent: 'center' }}>
          <button onClick={handleNext} disabled={isSpeaking} style={{ width: '100%', maxWidth: '300px' }}>
            {currentIndex === questions.length - 1 ? 'Submit Interview' : 'Next Question'}
          </button>
        </div>
      </div>
    </div>
  )
}

export default App
