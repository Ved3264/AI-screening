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
  const [showCountdown, setShowCountdown] = useState(false)
  const [countdown, setCountdown] = useState(3)
  const [hasIntroduced, setHasIntroduced] = useState(false)

  // Eye Tracking State
  const webcamRef = useRef(null)
  const [faceLandmarker, setFaceLandmarker] = useState(null)
  const [distractionScore, setDistractionScore] = useState(10)
  const [isDistracted, setIsDistracted] = useState(false)
  const lastVideoTime = useRef(-1)
  const requestRef = useRef(null)
  const distractionStartTime = useRef(null)
  const [totalDistractionTime, setTotalDistractionTime] = useState(0)
  const interviewStartTime = useRef(null)
  const lastDistractionCheck = useRef(Date.now())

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
        let interimTranscript = ''
        for (let i = event.resultIndex; i < event.results.length; ++i) {
          if (event.results[i].isFinal) {
            finalTranscript += event.results[i][0].transcript
          } else {
            interimTranscript += event.results[i][0].transcript
          }
        }
        if (interimTranscript) {
          console.log('Hearing (interim):', interimTranscript)
        }
        if (finalTranscript) {
          console.log('Captured answer:', finalTranscript)
          setCurrentAnswer(prev => {
            const newAnswer = prev + ' ' + finalTranscript
            console.log('Total answer so far:', newAnswer)
            return newAnswer
          })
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
        console.log('🎤 Microphone started - speak now!')
      } catch (error) {
        console.error('Failed to start microphone:', error)
      }
    }
  }

  const stopListening = () => {
    if (recognition) {
      recognition.stop()
      setIsRecording(false)
      console.log('🎤 Microphone stopped')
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

                // Improved eye tracking with better thresholds
                const blendshapes = results.faceBlendshapes[0].categories

                // Lower threshold for more sensitive detection
                const threshold = 0.3  // More sensitive (was 0.5)

                // Check all eye movement directions
                const lookLeft = blendshapes.find(b => b.categoryName === 'eyeLookOutRight')?.score || 0
                const lookRight = blendshapes.find(b => b.categoryName === 'eyeLookOutLeft')?.score || 0
                const lookUp = blendshapes.find(b => b.categoryName === 'eyeLookUpLeft')?.score || 0
                const lookUpRight = blendshapes.find(b => b.categoryName === 'eyeLookUpRight')?.score || 0
                const lookDown = blendshapes.find(b => b.categoryName === 'eyeLookDownLeft')?.score || 0
                const lookDownRight = blendshapes.find(b => b.categoryName === 'eyeLookDownRight')?.score || 0

                // Check if eyes are looking away in any direction
                const isLookingAway =
                  lookLeft > threshold ||
                  lookRight > threshold ||
                  lookUp > threshold ||
                  lookUpRight > threshold ||
                  lookDown > threshold ||
                  lookDownRight > threshold

                if (isLookingAway) {
                  handleDistraction(true)
                  // Red border and red eye boxes when distracted
                  ctx.strokeStyle = 'red'
                  ctx.lineWidth = 3
                  ctx.strokeRect(0, 0, canvas.width, canvas.height)

                  // Show which direction they're looking
                  const direction =
                    lookLeft > threshold ? 'LEFT' :
                      lookRight > threshold ? 'RIGHT' :
                        lookUp > threshold || lookUpRight > threshold ? 'UP' :
                          'DOWN'

                  ctx.fillStyle = 'red'
                  ctx.font = 'bold 16px Arial'
                  ctx.fillText(`Looking ${direction}!`, 10, 30)
                } else {
                  handleDistraction(false)
                  // Green indicator when focused
                  ctx.strokeStyle = '#00ff00'
                  ctx.lineWidth = 2
                  ctx.fillStyle = '#00ff00'
                  ctx.font = 'bold 14px Arial'
                  ctx.fillText('✓ Focused', 10, 25)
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
    const now = Date.now()
    const timeDiff = (now - lastDistractionCheck.current) / 1000 // in seconds
    lastDistractionCheck.current = now

    if (distracted) {
      if (!distractionStartTime.current) {
        distractionStartTime.current = Date.now()
      } else {
        const duration = Date.now() - distractionStartTime.current
        // Reduced tolerance: 1 second instead of 2 (more strict)
        if (duration > 1000) {
          setIsDistracted(true)
          // Accumulate distraction time
          setTotalDistractionTime(prev => prev + timeDiff)
          // More aggressive score penalty
          if (Math.random() > 0.85) { // Increased from 0.9 for more frequent penalties
            setDistractionScore(prev => {
              const newScore = Math.max(0, prev - 1)
              console.log(`⚠️ Distraction detected! Score: ${newScore}/10`)
              return newScore
            })
          }
        }
      }
    } else {
      // Reset distraction timer when looking back at screen
      if (distractionStartTime.current) {
        console.log('✅ Back to focus')
      }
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


  // Introduction and Countdown Logic
  useEffect(() => {
    if (hasStarted && !hasIntroduced) {
      // Pulsy introduces herself and explains all rules in chunks
      const introParts = [
        "Hi! I am Pulsy, an AI assistant for interview screening.",
        // "Before we begin, let me explain the rules.",
        // "First, I will be monitoring your eye movements throughout this interview to ensure you remain focused on the screen.",
        // "Second, please speak clearly when answering each question. Your responses will be recorded and evaluated.",
        // "Third, you will have 60 seconds to answer each question. A timer will be displayed on screen.",
        // "Fourth, please look directly at the screen at all times. Looking away will negatively impact your focus score.",
        // "And finally, your performance will be evaluated on background, technical knowledge, communication, and professionalism.",
        // "Now, let's begin with a 3-second countdown."
      ]
      speakMultiple(introParts)
      setHasIntroduced(true)
    }
  }, [hasStarted, hasIntroduced])

  // Countdown after introduction
  useEffect(() => {
    if (hasIntroduced && !isSpeaking && !showCountdown && currentIndex === 0 && !interviewStartTime.current) {
      setShowCountdown(true)
      setCountdown(3)
    }
  }, [hasIntroduced, isSpeaking, showCountdown, currentIndex])

  // Countdown timer
  useEffect(() => {
    if (showCountdown && countdown > 0) {
      const timer = setTimeout(() => {
        setCountdown(prev => prev - 1)
      }, 1000)
      return () => clearTimeout(timer)
    } else if (showCountdown && countdown === 0) {
      console.log('Countdown finished! Starting first question...')
      setShowCountdown(false)
      interviewStartTime.current = Date.now()
      // Start first question with a small delay to ensure speech synthesis is ready
      setTimeout(() => {
        if (questions.length > 0 && questions[currentIndex]) {
          console.log('Speaking first question:', questions[currentIndex].text)
          speakText(questions[currentIndex].text)
        } else {
          console.error('No questions available!')
        }
      }, 500) // 500ms delay to ensure smooth transition
    }
  }, [showCountdown, countdown, questions, currentIndex])

  // Question Flow Logic
  useEffect(() => {
    if (hasStarted && questions.length > 0 && questions[currentIndex] && !showCountdown && interviewStartTime.current) {
      // Only trigger for questions after the first one
      if (currentIndex > 0) {
        // Stop recording/timer when new question starts (AI speaks first)
        stopListening()
        setTimer(60)
        setCurrentAnswer('')

        // Speak
        speakText(questions[currentIndex].text)
      }
    }
    return () => {
      window.speechSynthesis.cancel()
      setIsSpeaking(false)
    }
  }, [currentIndex, questions, hasStarted, showCountdown])

  // Timer & Recording Start Logic (After AI finishes speaking)
  useEffect(() => {
    if (hasStarted && !isSpeaking && !submitting && !result && !showCountdown && interviewStartTime.current) {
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
  }, [isSpeaking, hasStarted, submitting, result, showCountdown])

  const speakText = (text) => {
    console.log('Speaking:', text)
    window.speechSynthesis.cancel()
    const utterance = new SpeechSynthesisUtterance(text)

    const play = () => {
      const voices = window.speechSynthesis.getVoices()
      console.log('Available voices:', voices.length)

      // Filter for high-quality voices (prefer Google and Microsoft premium voices)
      const highQualityVoices = voices.filter(v =>
        v.name.includes('Google') ||
        v.name.includes('Microsoft') ||
        v.localService === false // Cloud-based voices are usually higher quality
      )

      // Prefer FEMALE Indian English voices with best quality
      const preferredVoice =
        // First try: Female Indian English Google voices (best quality)
        highQualityVoices.find(v => v.lang === 'en-IN' && v.name.includes('Google') && v.name.includes('female')) ||
        highQualityVoices.find(v => v.lang === 'en-IN' && v.name.includes('Google')) ||
        // Second: Microsoft Female Indian voices
        voices.find(v => v.name.includes('Heera')) ||  // Female
        voices.find(v => v.name.includes('Swara')) ||  // Female
        // Third: Any Indian English cloud voice
        highQualityVoices.find(v => v.lang === 'en-IN') ||
        // Fourth: Male Indian voices (fallback)
        voices.find(v => v.name.includes('Ravi')) ||
        // Fifth: Any Indian English
        voices.find(v => v.lang.startsWith('en-IN')) ||
        // Sixth: High-quality female English voices
        highQualityVoices.find(v => v.lang.startsWith('en-') && (v.name.includes('female') || v.name.includes('Zira'))) ||
        // Seventh: High-quality English voices
        highQualityVoices.find(v => v.lang.startsWith('en-')) ||
        // Fallback: Any English voice
        voices.find(v => v.lang.startsWith('en'))

      if (preferredVoice) {
        utterance.voice = preferredVoice
        console.log('Using voice:', preferredVoice.name, '| Lang:', preferredVoice.lang, '| Quality:', preferredVoice.localService ? 'Local' : 'Cloud')
      }

      // Optimized settings for clarity and natural sound
      utterance.rate = 0.85  // Slower for better clarity and understanding
      utterance.pitch = 1.0  // Natural pitch
      utterance.volume = 1.0 // Maximum volume

      utterance.onstart = () => {
        console.log('Speech started')
        setIsSpeaking(true)
      }

      utterance.onend = () => {
        console.log('Speech ended')
        setIsSpeaking(false)
      }

      utterance.onerror = (event) => {
        console.error('Speech error:', event)
        setIsSpeaking(false)
      }

      try {
        window.speechSynthesis.speak(utterance)
        console.log('Speech synthesis initiated')
      } catch (error) {
        console.error('Failed to speak:', error)
        setIsSpeaking(false)
      }
    }

    // Ensure voices are loaded
    const voices = window.speechSynthesis.getVoices()
    if (voices.length === 0) {
      console.log('Waiting for voices to load...')
      window.speechSynthesis.addEventListener('voiceschanged', play, { once: true })
    } else {
      play()
    }
  }

  // Function to speak multiple sentences in sequence
  const speakMultiple = (sentences) => {
    let currentIndex = 0
    setIsSpeaking(true)

    const speakNext = () => {
      if (currentIndex < sentences.length) {
        const text = sentences[currentIndex]
        console.log(`Speaking part ${currentIndex + 1}/${sentences.length}:`, text)

        window.speechSynthesis.cancel()
        const utterance = new SpeechSynthesisUtterance(text)

        const voices = window.speechSynthesis.getVoices()

        // Filter for high-quality voices
        const highQualityVoices = voices.filter(v =>
          v.name.includes('Google') ||
          v.name.includes('Microsoft') ||
          v.localService === false
        )

        // Prefer FEMALE Indian English voices with best quality
        const preferredVoice =
          highQualityVoices.find(v => v.lang === 'en-IN' && v.name.includes('Google') && v.name.includes('female')) ||
          highQualityVoices.find(v => v.lang === 'en-IN' && v.name.includes('Google')) ||
          voices.find(v => v.name.includes('Heera')) ||  // Female
          voices.find(v => v.name.includes('Swara')) ||  // Female
          highQualityVoices.find(v => v.lang === 'en-IN') ||
          voices.find(v => v.name.includes('Ravi')) ||
          voices.find(v => v.lang.startsWith('en-IN')) ||
          highQualityVoices.find(v => v.lang.startsWith('en-') && (v.name.includes('female') || v.name.includes('Zira'))) ||
          highQualityVoices.find(v => v.lang.startsWith('en-')) ||
          voices.find(v => v.lang.startsWith('en'))

        if (preferredVoice) {
          utterance.voice = preferredVoice
        }

        utterance.rate = 0.85  // Slower for better clarity
        utterance.pitch = 1.0
        utterance.volume = 1.0

        utterance.onend = () => {
          console.log(`Part ${currentIndex + 1} finished`)
          currentIndex++
          if (currentIndex < sentences.length) {
            // Small delay between sentences
            setTimeout(speakNext, 300)
          } else {
            console.log('All parts finished')
            setIsSpeaking(false)
          }
        }

        utterance.onerror = (event) => {
          console.error(`Speech error on part ${currentIndex + 1}:`, event)
          currentIndex++
          if (currentIndex < sentences.length) {
            setTimeout(speakNext, 300)
          } else {
            setIsSpeaking(false)
          }
        }

        window.speechSynthesis.speak(utterance)
      }
    }

    speakNext()
  }

  const handleNext = () => {
    window.speechSynthesis.cancel()
    setIsSpeaking(false)
    stopListening()

    // Use '--' if no answer was provided
    const answerText = currentAnswer.trim() || '--'

    if (answerText === '--') {
      console.log('⚠️ No answer provided for question:', questions[currentIndex].text)
    } else {
      console.log('✅ Answer recorded:', answerText)
    }

    const newAnswers = [...answers, {
      question_id: questions[currentIndex].id,
      answer_text: answerText
    }]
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

    // Calculate total interview time
    const totalInterviewTime = interviewStartTime.current
      ? Math.floor((Date.now() - interviewStartTime.current) / 1000)
      : 0

    try {
      const response = await axios.post(`${API_URL}/submit`, {
        answers: finalAnswers,
        distraction_score: distractionScore,
        total_distraction_time: Math.floor(totalDistractionTime),
        total_interview_time: totalInterviewTime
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
    const formatTime = (seconds) => {
      const mins = Math.floor(seconds / 60)
      const secs = seconds % 60
      return `${mins}m ${secs}s`
    }

    return (
      <div className="container">
        <h1>Interview Results</h1>
        <div className="card">
          <div style={{ textAlign: 'center', marginBottom: '2rem' }}>
            <h2 style={{ fontSize: '3rem', color: 'var(--primary)', margin: 0 }}>{result.total_score}/10</h2>
            <p style={{ color: 'var(--text-secondary)' }}>Overall Score</p>
          </div>

          {/* Key Metrics Grid */}
          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
            gap: '1rem',
            marginBottom: '2rem',
            padding: '1rem',
            backgroundColor: '#f8fafc',
            borderRadius: '0.5rem'
          }}>
            <div style={{ textAlign: 'center' }}>
              <div style={{ fontSize: '1.5rem', fontWeight: 'bold', color: result.eye_monitoring_percentage >= 80 ? 'var(--success)' : 'var(--error)' }}>
                {result.eye_monitoring_percentage?.toFixed(1) || '100.0'}%
              </div>
              <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>Eye Monitoring</div>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>
                Distracted: {formatTime(result.total_distraction_time || 0)}
              </div>
            </div>

            <div style={{ textAlign: 'center' }}>
              <div style={{ fontSize: '1.5rem', fontWeight: 'bold', color: 'var(--primary)' }}>
                {result.confidence_score}/10
              </div>
              <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>Confidence</div>
            </div>

            <div style={{ textAlign: 'center' }}>
              <div style={{ fontSize: '1.5rem', fontWeight: 'bold', color: 'var(--primary)' }}>
                {result.communication_score}/10
              </div>
              <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>Communication</div>
            </div>

            <div style={{ textAlign: 'center' }}>
              <div style={{ fontSize: '1.5rem', fontWeight: 'bold', color: 'var(--primary)' }}>
                {result.professionalism_rating}/10
              </div>
              <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: '0.25rem' }}>Professionalism</div>
            </div>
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

      {/* Countdown Overlay */}
      {showCountdown && (
        <div style={{
          position: 'fixed',
          top: 0,
          left: 0,
          right: 0,
          bottom: 0,
          backgroundColor: 'rgba(0, 0, 0, 0.8)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          zIndex: 1000
        }}>
          <div style={{
            fontSize: '8rem',
            fontWeight: 'bold',
            color: 'white',
            animation: 'pulse 1s ease-in-out'
          }}>
            {countdown}
          </div>
        </div>
      )}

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
