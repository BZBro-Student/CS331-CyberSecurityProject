document.addEventListener("DOMContentLoaded", () => {
    updateValueOnSliderChange("weight-sender", "val-sender")
    updateValueOnSliderChange("weight-url", "val-url")
    updateValueOnSliderChange("weight-subject", "val-subject")
    updateValueOnSliderChange("weight-body", "val-body")
    updateValueOnSliderChange("threshold-body", "val-threshold-body")
})

const updateValueOnSliderChange = (sliderId, valId) => {
    let slider = document.getElementById(sliderId)
    let val = document.getElementById(valId)

    slider.addEventListener("input", e => {
        val.value = slider.value
        val.innerHTML = Math.round(slider.value * 100) + "%"
    })
}