#!groovy

@Library('katsdpjenkins@install_pinned_ng') _
katsdp.killOldJobs()
katsdp.setDependencies(['ska-sa/katsdpdockerbase/install_pinned_ng'])
katsdp.standardBuild(
    opencl: true,
    cuda: true,
    katsdpdockerbase_ref: 'refs/heads/install_pinned_ng'
)
katsdp.mail('sdpdev+katsdpsigproc@sarao.ac.za')
