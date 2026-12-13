const UPDATE_INTERVAL = 1000

document.addEventListener("DOMContentLoaded", () => {
    updateValueOnSliderChange("weight-sender", "val-sender")
    updateValueOnSliderChange("weight-url", "val-url")
    updateValueOnSliderChange("weight-subject", "val-subject")
    updateValueOnSliderChange("weight-body", "val-body")
    updateValueOnSliderChange("threshold-body", "val-threshold-body")

    const urlFieldElement = document.getElementById("url")
    updateURLFieldValue(urlFieldElement)

    setInterval(() => {
        const email = getEmailFieldValues()
        if (email !== null) {
            getEmailScore(email)
        }
    }, UPDATE_INTERVAL)
})

const updateValueOnSliderChange = (sliderId, valId) => {
    let slider = document.getElementById(sliderId)
    let val = document.getElementById(valId)

    slider.addEventListener("input", e => {
        val.value = slider.value
        val.innerHTML = Math.round(slider.value * 100) + "%"
    })
}

const updateURLFieldValue = urlFieldElement => {
    urlFieldElement.addEventListener("click", () => {
        if (urlFieldElement.getAttribute("value") === "checked") {
            urlFieldElement.setAttribute("value", "unchecked")
        } else {
            urlFieldElement.setAttribute("value", "checked")
        }
    })
}

// Returns an object with the text value of each email field
// Returns null if any value is empty
const getEmailFieldValues = () => {
    const senderFieldElement = document.getElementById("sender")
    const subjectFieldElement = document.getElementById("subject")
    const bodyFieldElement = document.getElementById("body")
    const urlFieldElement = document.getElementById("url")

    let email = {}

    if (senderFieldElement.value === "") {
        return null
    } else {
        email.sender = senderFieldElement.value
    }

    if (subjectFieldElement.value === "") {
        return null
    } else {
        email.subject = subjectFieldElement.value
    }

    if (bodyFieldElement.value === "") {
        return null
    } else {
        email.body = bodyFieldElement.value
    }

    email.hasUrl = urlFieldElement.getAttribute("value") === "checked"

    return email
}

const getEmailScore = async email => {
    const response = await fetch("/email", {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
        },
        body: JSON.stringify(email)
    })
    const json = await response.json()
    console.log(json)
}