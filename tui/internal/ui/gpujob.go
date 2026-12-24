package ui

// A measurement that holds the GPU, started from an action and read as the other jobs are: Tuned for this machine's
// sweeps, Measure routing and Measure again. One start (a free GPU first), one read (status, then the whole log), one
// account of the job this screen saw running and its end, and one Stop that is remembered.

import (
	"strings"

	tea "charm.land/bubbletea/v2"

	"github.com/JulianAbeleda/BoltBeam/tui/internal/jobs"
)

// GPUJob is the last read of such a job: the job, its log, the start this screen saw running (only its end is read) and
// the start whose end was read; Stopped says Stop was sent, so the end is not reported as a failure.
type GPUJob struct {
	Job         *jobs.Job
	Tail        []string
	Seen, Ended string
	Stopped     bool
}

type gpuStoppedMsg struct{ id, note string }

// startGPUJob starts argv as job id on a free GPU (two measurements on one GPU would both be wrong); started is the
// message that says it began.
func (m Model) startGPUJob(id string, argv []string, started func(*jobs.Job) tea.Msg) tea.Cmd {
	return func() tea.Msg {
		if live := gpuJobs(m.store); len(live) > 0 {
			return noteMsg(strings.ReplaceAll(vocab.Measure.Busy, "{id}", live[0].ID))
		}
		return m.launchJob(id, argv, vocab.Measure.StartFailed, started)
	}
}

func (m Model) launchJob(id string, argv []string, failure string, started func(*jobs.Job) tea.Msg) tea.Msg {
	job, err := m.store.Start(id, m.client.Repo, argv)
	if err != nil {
		return noteMsg(strings.ReplaceAll(failure, "{why}", err.Error()))
	}
	return started(&job)
}

func startedRun(job *jobs.Job) tea.Msg { return startedMsg(job.ID) }

const startFailed = "Start failed: {why}"
const stopFailed = "Stop failed: {why}"

// readJob reads job id and up to limit log lines; read is the message that carries them (a nil job: it never ran from here).
func (m Model) readJob(id string, limit int, read func(*jobs.Job, []string) tea.Msg) tea.Cmd {
	store := m.store
	return func() tea.Msg {
		job, err := store.Status(id)
		if err != nil {
			return read(nil, nil)
		}
		lines, _ := store.Tail(id, limit)
		return read(&job, lines)
	}
}

// stopGPUJob sends Stop to job id; said is what the page says once it is sent.
func (m Model) stopGPUJob(id, said string) tea.Cmd {
	return m.stopJob(id, vocab.Measure.StopFailed, gpuStoppedMsg{id, said})
}

func (m Model) stopJob(id, failure string, stopped tea.Msg) tea.Cmd {
	return func() tea.Msg {
		if _, err := m.store.Stop(id); err != nil {
			return noteMsg(strings.ReplaceAll(failure, "{why}", err.Error()))
		}
		return stopped
	}
}

// take keeps a read of job id and says whether it is running and whether the job this screen saw running has ended.
func (g *GPUJob) take(id string, job *jobs.Job, tail []string) (running, ended bool) {
	g.Job, g.Tail = job, tail
	switch {
	case job != nil && job.Alive && job.ID == id:
		g.Seen = job.StartedAt
		return true, false
	case job != nil && job.StartedAt == g.Seen && g.Ended != job.StartedAt:
		g.Ended = job.StartedAt
		return false, true
	}
	return false, false
}

// tickOn starts the clock when it is not ticking.
func (m *Model) tickOn() tea.Cmd {
	if m.ticking {
		return nil
	}
	m.ticking = true
	return tick()
}
