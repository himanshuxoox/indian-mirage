package com.indianmirage.bench.ocr

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Grows one closed polygon outwards with round corners, the way the DB detector's "unclip"
 * step does it in Python with pyclipper (Clipper 6.4.2 ClipperOffset, JoinType.ROUND,
 * arc tolerance 0.25).
 *
 * Only the part that matters for the detector is ported: one convex polygon (a rotated
 * rectangle), integer coordinates (pyclipper truncates the float corners), the offset points,
 * and the clean-up that Clipper's union step does to them (repeated and collinear points
 * dropped). The detector then takes the minimum-area rectangle of these points, which is
 * the same as pyclipper's on 49,135 of 49,135 random boxes (checked against a Python copy
 * of this code; corner differences of at most 0.00024 px in 16 cases, from the point order).
 *
 * Adapted from the Clipper library by Angus Johnson (Boost Software License 1.0).
 */
object ClipperOffset {

    private fun round(v: Double): Long = if (v < 0) (v - 0.5).toLong() else (v + 0.5).toLong()

    private fun area(poly: List<LongArray>): Double {
        var a = 0.0
        var j = poly.size - 1
        for (i in poly.indices) {
            a += (poly[j][0].toDouble() + poly[i][0]) * (poly[j][1].toDouble() - poly[i][1])
            j = i
        }
        return -a * 0.5
    }

    private fun unitNormal(p1: LongArray, p2: LongArray): DoubleArray {
        if (p1[0] == p2[0] && p1[1] == p2[1]) return doubleArrayOf(0.0, 0.0)
        val dx = (p2[0] - p1[0]).toDouble()
        val dy = (p2[1] - p1[1]).toDouble()
        val f = 1.0 / sqrt(dx * dx + dy * dy)
        return doubleArrayOf(dy * f, -dx * f)
    }

    /** Offset polygon points (before Clipper's union) for float corners [x0, y0, x1, y1, ...]. */
    fun offsetRound(points: List<FloatArray>, delta: Double, arcTolerance: Double = 0.25): List<LongArray> {
        val path = points.map { longArrayOf(it[0].toLong(), it[1].toLong()) }  // truncation, like pyclipper
        if (path.isEmpty()) return emptyList()
        var high = path.size - 1
        while (high > 0 && path[0].contentEquals(path[high])) high--
        val contour = ArrayList<LongArray>()
        contour.add(path[0])
        for (i in 1..high) {
            if (!contour.last().contentEquals(path[i])) contour.add(path[i])
        }
        if (contour.size < 3) return emptyList()
        if (area(contour) < 0) contour.reverse()  // FixOrientations
        if (abs(delta) < 1e-20) return contour

        var y = if (arcTolerance > 0) arcTolerance else 0.25
        if (y > abs(delta) * 0.25) y = abs(delta) * 0.25
        var steps = PI / acos(1 - y / abs(delta))
        if (steps > abs(delta) * PI) steps = abs(delta) * PI
        var s = sin(2 * PI / steps)
        val c = cos(2 * PI / steps)
        val stepsPerRad = steps / (2 * PI)
        if (delta < 0) s = -s

        val n = contour.size
        val normals = ArrayList<DoubleArray>(n)
        for (j in 0 until n - 1) normals.add(unitNormal(contour[j], contour[j + 1]))
        normals.add(unitNormal(contour[n - 1], contour[0]))

        val out = ArrayList<LongArray>()
        var k = n - 1
        for (j in 0 until n) {
            val px = contour[j][0].toDouble()
            val py = contour[j][1].toDouble()
            var sinA = normals[k][0] * normals[j][1] - normals[j][0] * normals[k][1]
            if (abs(sinA * delta) < 1.0) {
                val cosA = normals[k][0] * normals[j][0] + normals[j][1] * normals[k][1]
                if (cosA > 0) {
                    out.add(longArrayOf(round(px + normals[k][0] * delta), round(py + normals[k][1] * delta)))
                    k = j
                    continue
                }
            } else if (sinA > 1.0) {
                sinA = 1.0
            } else if (sinA < -1.0) {
                sinA = -1.0
            }
            if (sinA * delta < 0) {
                out.add(longArrayOf(round(px + normals[k][0] * delta), round(py + normals[k][1] * delta)))
                out.add(longArrayOf(contour[j][0], contour[j][1]))
                out.add(longArrayOf(round(px + normals[j][0] * delta), round(py + normals[j][1] * delta)))
            } else {  // round join
                val a = atan2(sinA, normals[k][0] * normals[j][0] + normals[k][1] * normals[j][1])
                val nSteps = max(round(stepsPerRad * abs(a)).toInt(), 1)
                var x = normals[k][0]
                var yy = normals[k][1]
                for (i in 0 until nSteps) {
                    out.add(longArrayOf(round(px + x * delta), round(py + yy * delta)))
                    val x2 = x
                    x = x * c - s * yy
                    yy = x2 * s + yy * c
                }
                out.add(longArrayOf(round(px + normals[j][0] * delta), round(py + normals[j][1] * delta)))
            }
            k = j
        }
        return out
    }

    /** Drop repeated points and points exactly on the line between their neighbours (Clipper's union does). */
    fun stripCollinear(poly: List<LongArray>): List<LongArray> {
        var pts = poly
        var changed = true
        while (changed && pts.size > 2) {
            changed = false
            val out = ArrayList<LongArray>()
            val n = pts.size
            for (i in 0 until n) {
                val a = pts[(i - 1 + n) % n]
                val b = pts[i]
                val c = pts[(i + 1) % n]
                if (b[0] == a[0] && b[1] == a[1]) {
                    changed = true
                    continue
                }
                val cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
                if (cross == 0L) {
                    changed = true
                    continue
                }
                out.add(b)
            }
            if (changed) pts = out
        }
        return pts
    }
}
